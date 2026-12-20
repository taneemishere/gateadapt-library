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
from pathlib import Path
from typing import Any

from .cache import EpisodeCache
from .errors import AgentError, InputError
from .guardrails import normalize_telemetry
from .models import Task

_LIB_DIR = Path(__file__).resolve().parent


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
    ):
        if budget_usd is not None:
            try:
                bf = float(budget_usd)
            except (TypeError, ValueError) as e:
                raise InputError(f"budget_usd must be a finite number >= 0, got {budget_usd!r}") from e
            if not math.isfinite(bf) or bf < 0.0:
                raise InputError(f"budget_usd must be a finite number >= 0, got {budget_usd!r}")
            budget_usd = bf
        self.run = run
        self.draws = max(1, int(draws))
        self.name = name or default_run_name(run)
        self.cache = cache if cache is not None else EpisodeCache()
        self.budget_usd = budget_usd
        self.spent_usd = 0.0  # cumulative cost_usd of fresh run() calls this session
        self.episodes = 0  # fresh run() calls this session
        self._lock = threading.Lock()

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
        while True:
            budget_exceeded: str | None = None
            with self._lock:
                scores = self.cache._data.get(key, ())
                if len(scores) > slot:
                    return scores[slot]
                if self.budget_usd is not None and self.spent_usd >= self.budget_usd:
                    budget_exceeded = (
                        f"budget cap exceeded before task {task.id!r}: "
                        f"spent ${self.spent_usd:.4f} >= --budget-usd ${self.budget_usd:.4f}"
                    )
                else:
                    self.episodes += 1
            if budget_exceeded is not None:
                self.flush()
                raise AgentError(budget_exceeded)
            try:
                raw = self.run(task, config)
            except (AgentError, InputError):
                self.flush()
                raise
            except Exception as e:  # noqa: BLE001, the user's agent failed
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
                    self.flush()
                    raise AgentError(
                        f"run() returned mapping on task {task.id!r} with no 'score' or 'passed' field"
                    )
                try:
                    score = 1.0 if val is True else (0.0 if val is False else float(val))
                except (TypeError, ValueError) as e:
                    self.flush()
                    raise AgentError(
                        f"run() returned non-numeric score {val!r} on task {task.id!r}"
                    ) from e
                try:
                    meta = normalize_telemetry(raw, f"run() on task {task.id!r}", err_cls=InputError)
                except InputError:
                    self.flush()
                    raise
            else:
                try:
                    score = float(raw)
                except (TypeError, ValueError) as e:
                    self.flush()
                    raise AgentError(
                        f"run() returned {type(raw).__name__} on task {task.id!r}; expected score in [0, 1]"
                    ) from e
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                self.flush()
                raise AgentError(
                    f"run() returned {score} on task {task.id!r}; scores must be in [0, 1]"
                )
            with self._lock:
                if meta and "cost_usd" in meta:
                    self.spent_usd += float(meta["cost_usd"])
                self.cache.append(key, score, meta=meta)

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
