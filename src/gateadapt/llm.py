"""LLM providers: stdlib OpenAI-compatible chat clients + a rate limiter.

Kept dependency-free on purpose, the library's live arm plugs any callable
``llm.chat(messages) -> str``; these are the reference implementations for
the hosted catalogs the research used (NVIDIA NIM and any OpenAI-compatible
endpoint, including local vLLM).

Rate limiting lives inside the client rather than the caller. A token
bucket refills ``max_rpm`` permits per minute and blocks when empty,
which keeps you under a provider cap without guessing per-request delays.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .errors import AgentError, InputError

NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NIM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

_LLM_COST_TLS = threading.local()


def _validate_rate(val: float | None, name: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise InputError(f"{name} must be a finite number >= 0, got {val!r}")
    try:
        f = float(val)
    except (TypeError, ValueError) as e:
        raise InputError(f"{name} must be a finite number >= 0, got {val!r}") from e
    if not math.isfinite(f) or f < 0.0:
        raise InputError(f"{name} must be a finite number >= 0, got {val!r}")
    return f


def _record_episode_llm_cost(cost: float | None) -> None:
    if not getattr(_LLM_COST_TLS, "active", False):
        return
    if cost is None:
        _LLM_COST_TLS.unknown = True
    else:
        _LLM_COST_TLS.recorded = True
        _LLM_COST_TLS.cost = float(getattr(_LLM_COST_TLS, "cost", 0.0)) + float(cost)


class ProviderError(RuntimeError):
    """Wraps a failed HTTP call. `status=None` means a transport failure
    (URLError/timeout), no HTTP status was ever received."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def transient_error(exc: Exception) -> bool:
    """Retryable provider failures: transport errors/timeouts and rate or
    server-side statuses. A permanent 4xx (other than 429) must not cost a
    retry round, note urllib's HTTPError IS an OSError, so we inspect the
    carried status rather than the exception type."""
    if isinstance(exc, ProviderError):
        return exc.status is None or exc.status == 429 or exc.status >= 500
    if isinstance(exc, OSError):
        return True
    message = str(exc)
    return "429" in message or "HTTP 5" in message


@dataclass(frozen=True)
class LLMResponse:
    content: str
    usage: dict[str, int] | None


def client_identity(client: Any) -> str:
    """Stable identity for the ambient, episode-affecting client params.

    The episode cache keys by (run name, task, config): anything that can
    change an episode's outcome but lives on the *client* rather than in
    the per-episode config must join the run name, otherwise switching
    model, temperature, or seed silently serves stale episodes. Model is
    always included; temperature/seed/max_tokens join only when set, so
    default-param clients keep their short identity. Accepts a raw client
    or a wrapper exposing `.client`."""
    model = getattr(client, "model", None) or getattr(
        getattr(client, "client", None), "model", "stub"
    )
    parts = [str(model)]
    for k in ("temperature", "seed", "max_tokens"):
        v = getattr(client, k, None)
        if v is None:
            v = getattr(getattr(client, "client", None), k, None)
        if v is not None:
            parts.append(f"{k}={v}")
    return "/".join(parts)


class RateLimiter:
    """Token bucket: `max_rpm` calls per rolling minute. `wait()` sleeps the
    caller until a permit is available."""

    def __init__(self, max_rpm: int = 36) -> None:
        self.max_rpm = max(1, max_rpm)
        self._interval = 60.0 / self.max_rpm
        self._next_ok = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            target = max(now, self._next_ok)
            self._next_ok = target + self._interval
        delay = target - now
        if delay > 0:
            time.sleep(delay)


class ChatClient:
    """Minimal OpenAI-compatible chat client (urllib, no SDK dep).

    `opener` is injectable so tests can stub the wire; `retries` bounds the
    transient-failure backoff ladder (15s, 30s, 60s, 120s caps)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        url: str,
        temperature: float | None = None,
        seed: int | None = None,
        max_tokens: int | None = None,
        timeout: int = 300,
        deadline: float | None = 600.0,
        max_rpm: int = 36,
        retries: int = 5,
        opener: Callable[..., Any] = urllib.request.urlopen,
        label: str = "LLM",
        input_cost_per_1m: float | None = None,
        output_cost_per_1m: float | None = None,
        cost_per_call_usd: float | None = None,
        model_pricing: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.url = url
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.timeout = timeout
        # `timeout` bounds each socket operation, so a server that trickles
        # bytes can hold a call open indefinitely; `deadline` bounds the
        # whole call in wall-clock seconds and turns a stall into a retry
        self.deadline = deadline
        self.retries = retries
        self.opener = opener
        self.label = label
        self.limiter = RateLimiter(max_rpm)
        self.input_cost_per_1m = _validate_rate(input_cost_per_1m, "input_cost_per_1m")
        self.output_cost_per_1m = _validate_rate(output_cost_per_1m, "output_cost_per_1m")
        self.cost_per_call_usd = _validate_rate(cost_per_call_usd, "cost_per_call_usd")
        validated_mp: dict[str, dict[str, float | None]] = {}
        if model_pricing is not None:
            for m_name, spec in model_pricing.items():
                if not isinstance(spec, dict):
                    raise InputError(f"model_pricing[{m_name!r}] must be a dict")
                validated_mp[str(m_name)] = {
                    "input_cost_per_1m": _validate_rate(spec.get("input_cost_per_1m"), f"model_pricing[{m_name!r}].input_cost_per_1m"),
                    "output_cost_per_1m": _validate_rate(spec.get("output_cost_per_1m"), f"model_pricing[{m_name!r}].output_cost_per_1m"),
                    "cost_per_call_usd": _validate_rate(spec.get("cost_per_call_usd"), f"model_pricing[{m_name!r}].cost_per_call_usd"),
                }
        self.model_pricing = validated_mp

    @property
    def has_pricing(self) -> bool:
        return (
            self.cost_per_call_usd is not None
            or self.input_cost_per_1m is not None
            or self.output_cost_per_1m is not None
            or bool(self.model_pricing)
        )

    def _rates_for(
        self, overrides: dict[str, Any], *, strict: bool
    ) -> tuple[float | None, float | None, float | None]:
        eff_model = str(overrides.get("model") or self.model)
        if eff_model in self.model_pricing:
            spec = self.model_pricing[eff_model]
            return (
                spec["cost_per_call_usd"],
                spec["input_cost_per_1m"],
                spec["output_cost_per_1m"],
            )
        if eff_model != self.model:
            if strict:
                raise AgentError(
                    f"budget_usd is set, but no pricing is configured for overridden model "
                    f"{eff_model!r} (client model is {self.model!r}; pass model_pricing)"
                )
            return (None, None, None)
        return (self.cost_per_call_usd, self.input_cost_per_1m, self.output_cost_per_1m)

    def _estimate_request_cost(
        self, messages: list[dict[str, Any]], overrides: dict[str, Any]
    ) -> float | None:
        fixed, in_r, out_r = self._rates_for(overrides, strict=True)
        if fixed is not None:
            return float(fixed)
        if in_r is None and out_r is None:
            return None
        in_rate = float(in_r or 0.0)
        out_rate = float(out_r or 0.0)
        eff_max = overrides["max_tokens"] if "max_tokens" in overrides else self.max_tokens
        if out_rate > 0.0:
            if eff_max is None or isinstance(eff_max, bool) or int(eff_max) < 1:
                raise AgentError(
                    f"budget_usd with token pricing requires explicit max_tokens >= 1 on "
                    f"{self.label} client or config so output spend is bounded"
                )
            est_out = int(eff_max)
        else:
            est_out = int(eff_max) if (eff_max is not None and not isinstance(eff_max, bool)) else 0
        # Strict UTF-8 byte upper bound over the ENTIRE serialized messages payload
        # (including role, content, name, tool_calls, and any forwarded fields) plus
        # per-message framing overhead: every BPE token spans >= 1 UTF-8 byte.
        est_in = len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 64 * len(messages)
        return (est_in * in_rate + est_out * out_rate) / 1_000_000.0

    def _actual_request_cost(
        self, usage: dict[str, int] | None, overrides: dict[str, Any]
    ) -> float | None:
        fixed, in_r, out_r = self._rates_for(overrides, strict=False)
        if fixed is not None:
            return float(fixed)
        if in_r is None and out_r is None:
            return None
        if usage is None:
            return None
        in_rate = float(in_r or 0.0)
        out_rate = float(out_r or 0.0)
        return (usage["prompt_tokens"] * in_rate + usage["completion_tokens"] * out_rate) / 1_000_000.0

    _OVERRIDES = ("model", "temperature", "seed", "max_tokens")

    def _request(
        self, messages: list[dict[str, Any]], **overrides: Any
    ) -> LLMResponse:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        # Per-call overrides (from the mutation's effective config) win over
        # client defaults, this is how a `patch: {model: ...}` actually
        # changes the served endpoint for that episode.
        for k in self._OVERRIDES:
            if k in overrides:
                payload[k] = overrides[k]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with self.opener(req, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise ProviderError(
                f"{self.label} request failed with HTTP {exc.code}: {body}",
                status=exc.code,
            ) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(
                f"{self.label} request failed: {exc.reason}", status=None
            ) from exc
        choices = raw.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        content = message.get("content")
        raw_usage = raw.get("usage")
        parsed_usage: dict[str, int] | None = None
        if isinstance(raw_usage, dict):
            pt = raw_usage.get("prompt_tokens")
            ct = raw_usage.get("completion_tokens")
            if (
                isinstance(pt, int)
                and not isinstance(pt, bool)
                and pt >= 0
                and isinstance(ct, int)
                and not isinstance(ct, bool)
                and ct >= 0
            ):
                parsed_usage = {"prompt_tokens": pt, "completion_tokens": ct}
        return LLMResponse(
            content=content if isinstance(content, str) else "",
            usage=parsed_usage,
        )

    def _request_with_deadline(
        self, messages: list[dict[str, Any]], **overrides: Any
    ) -> LLMResponse:
        if not self.deadline:
            return self._request(messages, **overrides)
        box: dict[str, Any] = {}

        def work() -> None:
            try:
                box["ok"] = self._request(messages, **overrides)
            except BaseException as e:  # noqa: BLE001, re-raised on the caller's thread
                box["err"] = e

        # a daemon thread: a call that never returns can't keep the process
        # alive after the gate moves on
        t = threading.Thread(target=work, daemon=True)
        t.start()
        t.join(self.deadline)
        if t.is_alive():
            raise ProviderError(
                f"{self.label} request gave no response within {self.deadline:g}s", status=None
            )
        if "err" in box:
            raise box["err"]
        return box["ok"]

    def chat(self, messages: list[dict[str, Any]], **overrides: Any) -> str:
        """One chat call, rate-limited, retried on transient failures.
        Per-call overrides merge into the payload (model, temperature, seed,
        max_tokens), a mutation's `patch` reaches the wire through these."""
        from .errors import AgentError
        from .surface import current_budget

        tracker = current_budget()
        self.limiter.wait()
        last: Exception | None = None
        for attempt in range(self.retries):
            reserved = 0.0
            if tracker is not None:
                est = self._estimate_request_cost(messages, overrides)
                if est is None:
                    raise AgentError(
                        f"budget_usd is set, but {self.label} client has no pricing configured "
                        "(set input_cost_per_1m/output_cost_per_1m or cost_per_call_usd)"
                    )
                reserved = tracker.reserve(
                    f"{self.label} request (attempt {attempt + 1})",
                    estimated_cost=est,
                    is_request=True,
                )
            try:
                resp = self._request_with_deadline(messages, **overrides)
            except Exception as e:  # noqa: BLE001, provider/network error
                if tracker is not None:
                    # Retain the conservative reservation on post-dispatch failure:
                    # timeouts/5xx/lost responses may still be billed, so a retry
                    # must never risk a second charge the cap cannot cover, and
                    # episode telemetry must include the conservatively charged spend.
                    _record_episode_llm_cost(reserved)
                    tracker.commit(
                        reserved,
                        reserved,
                        f"{self.label} failed attempt",
                        is_request=True,
                    )
                    if transient_error(e) and attempt < self.retries - 1 and not tracker.can_reserve(reserved):
                        raise AgentError(
                            f"budget cap exceeded before {self.label} retry (attempt {attempt + 2}): "
                            f"spent ${tracker.spent_usd:.4f} of --budget-usd ${tracker.cap_usd:.4f}"
                        ) from e
                elif self.has_pricing:
                    # Without a budget tracker, a failed post-dispatch attempt has
                    # unknown billability; mark episode cost unknown rather than
                    # reporting only a later retry's cost as the total.
                    _record_episode_llm_cost(None)
                last = e
                if not transient_error(e) or attempt == self.retries - 1:
                    raise
                wait = min(120, 15 * (2**attempt))
                # a stalled provider otherwise looks like a hung process
                print(
                    f"{self.label}: {e} · retry {attempt + 1}/{self.retries - 1} in {wait}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait)
            else:
                actual = self._actual_request_cost(resp.usage, overrides)
                if tracker is not None:
                    # If provider omitted usage on a token-priced call, retain the
                    # full conservative reservation rather than settling at $0.
                    settled = reserved if actual is None else actual
                    _record_episode_llm_cost(settled)
                    tracker.commit(
                        reserved,
                        settled,
                        f"{self.label} request",
                        is_request=True,
                    )
                elif self.has_pricing:
                    _record_episode_llm_cost(actual)
                return resp.content
        raise last  # type: ignore[misc]


class NvidiaNIMClient(ChatClient):
    """NVIDIA NIM hosted catalog, OpenAI-compatible wire format."""

    def __init__(self, api_key: str, model: str = NIM_MODEL, **kwargs: Any) -> None:
        if not api_key:
            raise RuntimeError("NVIDIA_API_KEY is required for the NIM provider")
        super().__init__(
            api_key=api_key, model=model, url=NIM_URL, label="NIM", **kwargs
        )

    @classmethod
    def from_env(cls, model: str = NIM_MODEL, **kwargs: Any) -> NvidiaNIMClient:
        return cls(
            os.environ.get("NVIDIA_API_KEY", ""),
            model=os.environ.get("NIM_MODEL", model),
            **kwargs,
        )


def client_from_keyfile(path: str, model: str = NIM_MODEL, **kwargs: Any) -> NvidiaNIMClient:
    """Convenience: read a bare API key from a file (e.g. ~/gateadapt/nvapi_key)."""
    with open(path, encoding="utf-8") as f:
        key = f.read().strip()
    return NvidiaNIMClient(api_key=key, model=model, **kwargs)
