"""Episode cache: run() results keyed by (run name, task fingerprint,
effective-config fingerprint). Each key holds a list of draw scores; the
draw index is a slot, the same (task, config) pair always returns the same
score for a slot, which is what makes paired comparisons deterministic on
cached data.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .errors import InputError
from .ledger import ledger_lock


def _fp(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _read_cache_blob(
    path: Path,
) -> tuple[dict[str, list[float]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and set(raw) <= {"episodes", "generated", "meta"} and raw:
            episodes = raw.get("episodes", {})
            generated = raw.get("generated", {})
            meta = raw.get("meta", {})
        else:
            episodes = raw
            generated = {}
            meta = {}
        data = {k: [float(x) for x in v] for k, v in episodes.items()}
        return data, dict(generated), dict(meta)
    except (ValueError, TypeError, AttributeError) as e:
        raise InputError(
            f"episode cache {path} is not a valid cache ({e}); "
            "move it aside to start a fresh one"
        ) from e


class EpisodeCache:
    """Episode scores, plus G2 generated batches: a generator call is paid
    work too, so a rerun replays the same items instead of minting (and
    paying for) new ones.

    On disk: {"episodes": {...}, "generated": {...}}. A flat file of
    episodes only (the pre-0.6 format) still loads. Multi-process saves
    lock-and-merge under a sidecar `.lock` file so parallel jobs never
    clobber each other's new episodes."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._data: dict[str, list[float]] = {}
        self.generated: dict[str, list[dict[str, Any]]] = {}
        self.meta: dict[str, list[dict[str, Any]]] = {}
        if self.path and self.path.exists():
            try:
                with ledger_lock(self.path):
                    if self.path.exists():
                        self._data, self.generated, self.meta = _read_cache_blob(self.path)
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                    raise
                # Read-only cache directory or mount (:ro): cannot create a sidecar
                # .lock file, so load the existing cache snapshot directly without locking.
                self._data, self.generated, self.meta = _read_cache_blob(self.path)

    def key(self, run_name: str, task_fp: str, config: dict) -> str:
        return f"{run_name}|{task_fp}|{_fp(config)}"

    def append(self, key: str, score: float, meta: dict[str, Any] | None = None) -> int:
        draws = self._data.setdefault(key, [])
        draws.append(float(score))
        slot = len(draws) - 1
        if meta:
            mlist = self.meta.setdefault(key, [])
            while len(mlist) < slot:
                mlist.append({})
            mlist.append(dict(meta))
        return slot

    def get_meta(self, key: str, slot: int) -> dict[str, Any]:
        mlist = self.meta.get(key)
        if mlist and slot < len(mlist):
            return dict(mlist[slot])
        return {}

    def __len__(self) -> int:
        return len(self._data)

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_lock(self.path):
            if self.path.exists():
                disk_data, disk_gen, disk_meta = _read_cache_blob(self.path)
                for k, draws in self._data.items():
                    local_meta = self.meta.get(k)
                    existing = disk_data.get(k)
                    if existing is None:
                        disk_data[k] = list(draws)
                        if local_meta is not None:
                            disk_meta[k] = [dict(m) for m in local_meta]
                    elif len(draws) > len(existing):
                        # Keep existing on-disk scores and their paired metadata
                        # untouched for overlapping slots; only append (score, meta)
                        # together for newly added tail slots.
                        base_len = len(existing)
                        disk_data[k] = existing + list(draws[base_len:])
                        if local_meta is not None and len(local_meta) > base_len:
                            existing_m = list(disk_meta.get(k, []))
                            while len(existing_m) < base_len:
                                existing_m.append({})
                            disk_meta[k] = existing_m + [
                                dict(m) for m in local_meta[base_len:]
                            ]
                for k, batch in self.generated.items():
                    if k not in disk_gen:
                        disk_gen[k] = batch
                self._data = disk_data
                self.generated = disk_gen
                self.meta = disk_meta
            # write-then-rename so a kill mid-save can't truncate the live
            # file; the PID-scoped temp name avoids collisions under lock
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
            blob: dict[str, Any] = {"episodes": self._data, "generated": self.generated}
            if self.meta:
                blob["meta"] = self.meta
            tmp.write_text(json.dumps(blob, sort_keys=True), encoding="utf-8")
            tmp.replace(self.path)
