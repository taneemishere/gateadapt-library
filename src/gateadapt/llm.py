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
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NIM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"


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
    usage: dict[str, int]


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
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.cost_per_call_usd = cost_per_call_usd

    @property
    def has_pricing(self) -> bool:
        return (
            self.cost_per_call_usd is not None
            or self.input_cost_per_1m is not None
            or self.output_cost_per_1m is not None
        )

    def _estimate_request_cost(
        self, messages: list[dict[str, Any]], overrides: dict[str, Any]
    ) -> float | None:
        if self.cost_per_call_usd is not None:
            return float(self.cost_per_call_usd)
        if self.input_cost_per_1m is None and self.output_cost_per_1m is None:
            return None
        in_rate = float(self.input_cost_per_1m or 0.0)
        out_rate = float(self.output_cost_per_1m or 0.0)
        # Conservative upper bound: ~1 token per 3 chars of input + max_tokens output
        chars = sum(len(str(m.get("content", ""))) for m in messages)
        est_in = max(1, (chars + 2) // 3)
        est_out = int(overrides.get("max_tokens") or self.max_tokens or 1024)
        return (est_in * in_rate + est_out * out_rate) / 1_000_000.0

    def _actual_request_cost(self, usage: dict[str, int]) -> float | None:
        if self.cost_per_call_usd is not None:
            return float(self.cost_per_call_usd)
        if self.input_cost_per_1m is None and self.output_cost_per_1m is None:
            return None
        in_rate = float(self.input_cost_per_1m or 0.0)
        out_rate = float(self.output_cost_per_1m or 0.0)
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        return (p_tok * in_rate + c_tok * out_rate) / 1_000_000.0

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
        usage = raw.get("usage") or {}
        return LLMResponse(
            content=content if isinstance(content, str) else "",
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            },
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
                    tracker.abort(reserved, is_request=True)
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
                if tracker is not None:
                    actual = self._actual_request_cost(resp.usage)
                    tracker.commit(
                        reserved,
                        actual,
                        f"{self.label} request",
                        is_request=True,
                    )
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
