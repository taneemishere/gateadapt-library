"""RunSurface: adapts the user's run(task, config) -> score into paired,
draw-indexed, cached episodes.

Every measurement call picks one draw slot idx in [0, draws) and evaluates
BOTH arms at that slot, the analogue of a shared random seed per item.
Cache misses call run() exactly once per (task, config, slot) and are
reused across measurements; beyond `draws` slots the cache serves old
draws, so repeat measurements are free but stale, matching the honesty
contract that a slot is one episode.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
import threading
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .cache import EpisodeCache
from .errors import AgentError, InputError
from .guardrails import normalize_telemetry
from .models import Task

_LIB_DIR = Path(__file__).resolve().parent
_BUDGET_TLS = threading.local()


def current_budget() -> BudgetTracker | None:
    """Return the active BudgetTracker for the current thread, if any."""
    return getattr(_BUDGET_TLS, "tracker", None)


class BudgetTracker:
    """Thread-safe cumulative USD spend limiter with pre-call reservation.

    Reserves spend BEFORE releasing the lock so parallel workers cannot race
    past `--budget-usd`. When per-call cost is not known upfront, the first
    probe call is serialized to establish a conservative upper bound
    (`max_seen_cost`) before parallel dispatch resumes. Fails closed when cost
    cannot be determined.
    """

    def __init__(self, cap_usd: float) -> None:
        try:
            bf = float(cap_usd)
        except (TypeError, ValueError) as e:
            raise InputError(f"budget_usd must be a finite number >= 0, got {cap_usd!r}") from e
        if not math.isfinite(bf) or bf < 0.0:
            raise InputError(f"budget_usd must be a finite number >= 0, got {cap_usd!r}")
        self.cap_usd = bf
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        self.max_seen_cost = 0.0
        self.calls_completed = 0
        self.in_flight = 0
        self._cond = threading.Condition()

    @contextmanager
    def activate(self):
        prev = getattr(_BUDGET_TLS, "tracker", None)
        prev_ep = getattr(_BUDGET_TLS, "ep_direct_cost", None)
        _BUDGET_TLS.tracker = self
        _BUDGET_TLS.ep_direct_cost = 0.0
        try:
            yield self
        finally:
            _BUDGET_TLS.tracker = prev
            _BUDGET_TLS.ep_direct_cost = prev_ep

    def note_direct_cost(self, cost: float) -> None:
        cur = getattr(_BUDGET_TLS, "ep_direct_cost", None)
        if cur is not None:
            _BUDGET_TLS.ep_direct_cost = cur + cost

    def consume_direct_cost(self) -> float:
        cur = float(getattr(_BUDGET_TLS, "ep_direct_cost", 0.0) or 0.0)
        _BUDGET_TLS.ep_direct_cost = 0.0
        return cur

    def reserve(
        self,
        label: str,
        estimated_cost: float | None = None,
        *,
        is_request: bool = False,
    ) -> float:
        with self._cond:
            if self.cap_usd <= 0.0:
                raise AgentError(
                    f"budget cap exceeded before {label}: --budget-usd is ${self.cap_usd:.4f}"
                )
            if not is_request and estimated_cost is None:
                while self.calls_completed == 0 and self.in_flight > 0:
                    self._cond.wait()
            est = float(estimated_cost) if estimated_cost is not None else self.max_seen_cost
            if self.spent_usd >= self.cap_usd - 1e-12:
                raise AgentError(
                    f"budget cap exceeded before {label}: "
                    f"spent ${self.spent_usd:.4f} >= --budget-usd ${self.cap_usd:.4f}"
                )
            if est > 0.0 and self.spent_usd + self.reserved_usd + est > self.cap_usd + 1e-12:
                proj = self.spent_usd + self.reserved_usd + est
                raise AgentError(
                    f"budget cap exceeded before {label}: "
                    f"projected ${proj:.4f} > --budget-usd ${self.cap_usd:.4f}"
                )
            self.reserved_usd += est
            if not is_request:
                self.in_flight += 1
            return est

    def commit(
        self,
        reserved: float,
        actual_cost: float | None,
        label: str,
        *,
        is_request: bool = False,
    ) -> None:
        with self._cond:
            self.reserved_usd = max(0.0, self.reserved_usd - reserved)
            if not is_request:
                self.in_flight = max(0, self.in_flight - 1)
            if actual_cost is None:
                self.spent_usd += reserved
                self._cond.notify_all()
                raise AgentError(
                    f"budget_usd is set, but {label} did not report 'cost_usd' telemetry"
                )
            cost = float(actual_cost)
            self.spent_usd += cost
            if is_request:
                self.note_direct_cost(cost)
            self.calls_completed += 1
            if cost > self.max_seen_cost:
                self.max_seen_cost = cost
            over = self.spent_usd > self.cap_usd + 1e-12
            spent = self.spent_usd
            self._cond.notify_all()
        if over:
            raise AgentError(
                f"budget cap exceeded after {label}: "
                f"spent ${spent:.4f} > --budget-usd ${self.cap_usd:.4f}"
            )

    def can_reserve(self, estimated_cost: float) -> bool:
        with self._cond:
            if self.cap_usd <= 0.0 or self.spent_usd >= self.cap_usd - 1e-12:
                return False
            if estimated_cost > 0.0 and self.spent_usd + self.reserved_usd + estimated_cost > self.cap_usd + 1e-12:
                return False
            return True

    def abort(self, reserved: float, *, is_request: bool = False) -> None:
        with self._cond:
            self.reserved_usd = max(0.0, self.reserved_usd - reserved)
            if not is_request:
                self.in_flight = max(0, self.in_flight - 1)
            self._cond.notify_all()


def code_fingerprint(paths: list[str | Path]) -> str:
    """Short hash of the bytes of every file under `paths` (files or
    directories, walked in sorted order, caches and dotfiles skipped)."""
    h = hashlib.sha1()
    for root in paths:
        root = Path(root)
        files = [root] if root.is_file() else sorted(
            p for p in root.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and not any(part.startswith(".") for part in p.relative_to(root).parts)
        )
        for f in files:
            h.update(str(f.relative_to(root.parent) if root.is_dir() else f.name).encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


def default_run_name(run: Callable[..., Any]) -> str:
    """`run`'s qualname plus a hash of the file that defines it, so editing
    the agent can't serve episodes cached from the old code. gateadapt's
    own files are never hashed: a library upgrade must not throw away paid
    live episodes. Callables without a readable source keep the bare name."""
    name = getattr(run, "__qualname__", "run")
    try:
        src = Path(inspect.getsourcefile(run) or "").resolve()
    except (TypeError, OSError):
        return name
    if not src.is_file() or _LIB_DIR in src.parents:
        return name
    return f"{name}#{code_fingerprint([src])}"


class RunSurface:
    def __init__(
        self,
        run: Callable[[Task, dict], float],
        draws: int = 3,
        name: str | None = None,
        cache: EpisodeCache | None = None,
        budget_usd: float | None = None,
        max_call_cost_usd: float | None = None,
        bounds: tuple[float, float] | None = None,
    ):
        self.budget: BudgetTracker | None = (
            BudgetTracker(budget_usd) if budget_usd is not None else None
        )
        if max_call_cost_usd is not None:
            if isinstance(max_call_cost_usd, bool):
                raise InputError(
                    f"max_call_cost_usd must be a finite number >= 0, got {max_call_cost_usd!r}"
                )
            try:
                mf = float(max_call_cost_usd)
            except (TypeError, ValueError) as e:
                raise InputError(
                    f"max_call_cost_usd must be a finite number >= 0, got {max_call_cost_usd!r}"
                ) from e
            if not math.isfinite(mf) or mf < 0.0:
                raise InputError(
                    f"max_call_cost_usd must be a finite number >= 0, got {max_call_cost_usd!r}"
                )
            max_call_cost_usd = mf
        provider_budgeted = bool(getattr(run, "_gateadapt_provider_budgeted", False))
        if (
            self.budget is not None
            and self.budget.cap_usd > 0.0
            and not provider_budgeted
            and max_call_cost_usd is None
        ):
            raise InputError(
                "budget_usd with a custom --run/--cmd runner requires --max-call-cost-usd "
                "(the conservative per-call cost ceiling) to enforce a hard pre-dispatch cap"
            )
        self.max_call_cost_usd: float | None = max_call_cost_usd
        self.bounds: tuple[float, float] | None = bounds
        self.run = run
        self.draws = max(1, int(draws))
        base_name = name or default_run_name(run)
        if bounds is not None:
            base_name = f"{base_name}@bounds={bounds[0]:g}:{bounds[1]:g}"
        self.name = base_name
        self.cache = cache if cache is not None else EpisodeCache()
        self.budget_usd = self.budget.cap_usd if self.budget is not None else None
        self.episodes = 0  # fresh run() calls this session
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        return self.budget.spent_usd if self.budget is not None else 0.0

    def _config_fp(self, config: dict) -> str:
        blob = json.dumps(config, sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    def draw(self, task: Task, config: dict, idx: int) -> float:
        """Score for (task, config) at draw slot idx, cached and thread-safe.

        `run(task, config)` may return a plain float in [0, 1], or a mapping
        with 'score'/'passed' plus optional guardrail telemetry ('cost_usd',
        'latency_ms', 'violations')."""
        key = self.cache.key(self.name, task.fingerprint, config)
        slot = min(idx, self.draws - 1)
        label = f"task {task.id!r}"
        while True:
            with self._lock:
                scores = self.cache._data.get(key, ())
                if len(scores) > slot:
                    return scores[slot]
            provider_budgeted = bool(getattr(self.run, "_gateadapt_provider_budgeted", False))
            reserved = 0.0
            if self.budget is not None and not provider_budgeted:
                try:
                    reserved = self.budget.reserve(label, estimated_cost=self.max_call_cost_usd)
                except AgentError:
                    self.flush()
                    raise
            elif self.budget is not None and self.budget.cap_usd <= 0.0:
                self.flush()
                raise AgentError(
                    f"budget cap exceeded before {label}: --budget-usd is ${self.budget.cap_usd:.4f}"
                )
            with self._lock:
                self.episodes += 1
            try:
                if self.budget is not None:
                    with self.budget.activate():
                        raw = self.run(task, config)
                        direct_cost = self.budget.consume_direct_cost()
                else:
                    raw = self.run(task, config)
                    direct_cost = 0.0
            except (AgentError, InputError):
                if self.budget is not None and not provider_budgeted:
                    try:
                        self.budget.commit(reserved, reserved, f"{label} failed attempt")
                    except AgentError:
                        pass
                self.flush()
                raise
            except Exception as e:  # noqa: BLE001, the user's agent failed
                if self.budget is not None and not provider_budgeted:
                    try:
                        self.budget.commit(reserved, reserved, f"{label} failed attempt")
                    except AgentError:
                        pass
                # what was measured so far is real work, keep it
                self.flush()
                raise AgentError(
                    f"run() raised {type(e).__name__} on task {task.id!r}: {e}"
                ) from e
            meta: dict[str, Any] | None = None
            if isinstance(raw, Mapping):
                val = next(
                    (raw[k] for k in ("score", "reward", "passed", "pass", "success") if k in raw and raw[k] is not None),
                    None,
                )
                if val is None:
                    if self.budget is not None:
                        self.budget.abort(reserved)
                    self.flush()
                    raise AgentError(
                        f"run() returned mapping on task {task.id!r} with no 'score' or 'passed' field"
                    )
                try:
                    score = 1.0 if val is True else (0.0 if val is False else float(val))
                except (TypeError, ValueError) as e:
                    if self.budget is not None:
                        self.budget.abort(reserved)
                    self.flush()
                    raise AgentError(
                        f"run() returned non-numeric score {val!r} on task {task.id!r}"
                    ) from e
                try:
                    meta = normalize_telemetry(raw, f"run() on task {task.id!r}", err_cls=InputError)
                except InputError:
                    if self.budget is not None:
                        self.budget.abort(reserved)
                    self.flush()
                    raise
            else:
                try:
                    score = float(raw)
                except (TypeError, ValueError) as e:
                    if self.budget is not None:
                        self.budget.abort(reserved)
                    self.flush()
                    raise AgentError(
                        f"run() returned {type(raw).__name__} on task {task.id!r}; expected score in [0, 1]"
                    ) from e
            lo_b, hi_b = self.bounds if self.bounds is not None else (0.0, 1.0)
            if not math.isfinite(score) or not lo_b <= score <= hi_b:
                if self.budget is not None:
                    self.budget.abort(reserved)
                self.flush()
                raise AgentError(
                    f"run() returned {score} on task {task.id!r}; scores must be in [{lo_b:g}, {hi_b:g}]"
                )
            if self.bounds is not None:
                score = (score - lo_b) / (hi_b - lo_b)
            with self._lock:
                self.cache.append(key, score, meta=meta)
            if self.budget is not None:
                reported_cost = float(meta["cost_usd"]) if (meta and "cost_usd" in meta) else None
                if provider_budgeted:
                    # Provider client already committed per-request spend; if a
                    # custom stub skipped ChatClient.chat, still enforce reported_cost.
                    if direct_cost <= 0.0:
                        try:
                            self.budget.commit(0.0, reported_cost, label, is_request=True)
                        except AgentError:
                            self.flush()
                            raise
                else:
                    if direct_cost > 0.0:
                        delta = max(0.0, (reported_cost - direct_cost)) if reported_cost is not None else 0.0
                        try:
                            self.budget.commit(reserved, delta, label)
                        except AgentError:
                            self.flush()
                            raise
                    else:
                        try:
                            self.budget.commit(reserved, reported_cost, label)
                        except AgentError:
                            self.flush()
                            raise

    def get_meta(self, task: Task, config: dict, idx: int) -> dict[str, Any]:
        key = self.cache.key(self.name, task.fingerprint, config)
        slot = min(idx, self.draws - 1)
        with self._lock:
            return self.cache.get_meta(key, slot)

    def pair_at(
        self, task: Task, base_cfg: dict, mut_cfg: dict, idx: int
    ) -> tuple[float, float]:
        base = self.draw(task, base_cfg, idx)
        mut = self.draw(task, mut_cfg, idx)
        return base, mut

    def pair_meta_at(
        self, task: Task, base_cfg: dict, mut_cfg: dict, idx: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return self.get_meta(task, base_cfg, idx), self.get_meta(task, mut_cfg, idx)

    def pair(
        self, task: Task, base_cfg: dict, mut_cfg: dict, rng: random.Random
    ) -> tuple[float, float]:
        return self.pair_at(task, base_cfg, mut_cfg, rng.randrange(self.draws))

    def flush(self) -> None:
        with self._lock:
            self.cache.save()
