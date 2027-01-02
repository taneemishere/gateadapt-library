"""Offline eval adapters and external-command runner.

Two ways to put GateAdapt in front of an existing agent stack without
rewriting the agent into a Python ``run(task, config) -> float`` function:

1. **Offline comparison** (``load_eval_run`` / ``compare_runs`` / ``gateadapt compare``):
   read paired per-task scores from another runner's output files — generic
   JSONL/CSV, Inspect AI (``.eval`` zip or ``.json``), promptfoo (JSON/JSONL),
   Harbor (job directory or ``result.json``), or CTRF (``ctrf.json``) — and
   feed them through the exact same ``Gate`` pipeline (paired exact McNemar
   / sign-flip permutation test, level-matched CI, scope filtering, heterogeneity narrowing,
   transfer probe, reserve synthesis, family alpha budgets, ledger).

2. **External command runner** (``command_run`` / ``--cmd``):
   wrap any executable (TypeScript, Go, Rust, shell script, container wrapper)
   that reads ``{"task": ..., "config": ...}`` JSON on stdin and prints
   ``{"score": 0.0..1.0}`` (or ``{"passed": true|false}`` or a bare number)
   on stdout.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import lzma
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .decks import check_disjoint, load_tasks
from .errors import AgentError, InputError
from .gate import Gate, g0_check
from .guardrails import Guardrails, normalize_telemetry, validate_telemetry_completeness
from .ledger import _append, build_fragment, ledger_lock
from .models import Decision, Mutation, Task, Verdict
from .multimetric import (
    MetricSpec,
    evaluate_multi_metric,
    parse_metric_spec,
    resolve_metric_policy,
)
from .scope import infer_spec
from .stats import MIN_NI_MARGIN, PairedResult, eval_pair, eval_pair_trials, parse_bounds

SUPPORTED_FORMATS = ("auto", "jsonl", "csv", "inspect", "promptfoo", "harbor", "ctrf", "junit")

_ACTIVE_BOUNDS: ContextVar[tuple[float, float] | None] = ContextVar("_ACTIVE_BOUNDS", default=None)

_INSPECT_GRADES = {
    "c": 1.0,
    "correct": 1.0,
    "p": 0.5,
    "partial": 0.5,
    "i": 0.0,
    "incorrect": 0.0,
    "n": 0.0,
    "noanswer": 0.0,
    "e": 0.0,
}

_BOOL_STRINGS = {
    "true": 1.0,
    "pass": 1.0,
    "passed": 1.0,
    "yes": 1.0,
    "false": 0.0,
    "fail": 0.0,
    "failed": 0.0,
    "no": 0.0,
}


@dataclass(frozen=True)
class EvalScore:
    """One recorded task outcome from an eval log."""

    id: str
    score: float
    tags: dict[str, Any] = field(default_factory=dict)
    cost_usd: float | None = None
    latency_ms: float | None = None
    violations: tuple[str, ...] = ()
    trials: tuple[float, ...] = ()

    def to_run_value(self, score_override: float | None = None) -> float | dict[str, Any]:
        sc = self.score if score_override is None else score_override
        if self.cost_usd is None and self.latency_ms is None and not self.violations:
            return sc
        out: dict[str, Any] = {"score": sc}
        if self.cost_usd is not None:
            out["cost_usd"] = self.cost_usd
        if self.latency_ms is not None:
            out["latency_ms"] = self.latency_ms
        if self.violations:
            out["violations"] = list(self.violations)
        return out


_CSV_TELEMETRY_COLS = frozenset(
    {"cost_usd", "cost", "latency_ms", "latency", "duration_ms", "violations", "violation"}
)


# ------------------------------------------------------------ value helpers


def _coerce_score(
    value: Any,
    where: str,
    *,
    allow_grades: bool = False,
    allow_bool_strings: bool = False,
    err_cls: type[Exception] = InputError,
) -> float:
    bounds = _ACTIVE_BOUNDS.get()
    if isinstance(value, bool):
        f = 1.0 if value else 0.0
    elif isinstance(value, int | float):
        f = float(value)
    elif isinstance(value, str):
        s = value.strip()
        low = s.lower()
        if allow_grades and low in _INSPECT_GRADES:
            f = _INSPECT_GRADES[low]
        elif allow_bool_strings and low in _BOOL_STRINGS:
            f = _BOOL_STRINGS[low]
        else:
            try:
                f = float(s)
            except ValueError as e:
                raise err_cls(f"{where}: non-numeric score {value!r}") from e
    else:
        raise err_cls(f"{where}: expected numeric or boolean score, got {type(value).__name__}")
    if not math.isfinite(f):
        raise err_cls(f"{where}: score {f} is not finite")
    if bounds is not None:
        lo, hi = bounds
        if not (lo - 1e-12 <= f <= hi + 1e-12):
            raise err_cls(
                f"{where}: score {f} is outside declared bounds [{lo:g}, {hi:g}]"
            )
        return min(1.0, max(0.0, (f - lo) / (hi - lo)))
    if not 0.0 <= f <= 1.0:
        raise err_cls(
            f"{where}: score {f} is outside [0, 1] (declare --bounds LO:HI for non-[0, 1] scales)"
        )
    return f


def _scalar_tags(obj: Any) -> dict[str, Any]:
    """Keep scalar (and nested scalar-dict) fields safe for scope evaluation."""
    if not isinstance(obj, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if not isinstance(k, str):
            continue
        if isinstance(v, str | int | float | bool) or v is None:
            out[k] = v
        elif isinstance(v, Mapping):
            sub = _scalar_tags(v)
            if sub:
                out[k] = sub
    return out


def _coerce_csv_tag(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if s and not (len(s) > 1 and s[0] == "0" and s[1].isdigit()):
        try:
            return int(s)
        except ValueError:
            pass
        try:
            f = float(s)
            if math.isfinite(f):
                return f
        except ValueError:
            pass
    return s


_HARBOR_HASH_RE = re.compile(r"^[A-Za-z0-9]{6,12}$")


def _strip_harbor_trial_suffix(name: str) -> str:
    """Harbor trial dirs are `<task_name>__<short_hash>`; strip only genuine
    short alphanumeric trial hashes so task names containing `__` (like
    `suite__task_a`) are preserved intact."""
    head, sep, tail = name.rpartition("__")
    if not (sep and head and tail):
        return name
    if _HARBOR_HASH_RE.match(tail) and (
        any(c.isdigit() for c in tail)
        or (any(c.isupper() for c in tail) and any(c.islower() for c in tail))
    ):
        return head
    return name


def _read_text(path: Path, encoding: str = "utf-8") -> str:
    try:
        return path.read_text(encoding=encoding)
    except UnicodeDecodeError as e:
        raise InputError(f"{path}: file is not valid UTF-8 ({e})") from e


def _read_json(path: Path) -> Any:
    try:
        return json.loads(_read_text(path))
    except ValueError as e:
        raise InputError(f"{path}: not valid JSON ({e})") from e


# -------------------------------------------------------- format detection


def detect_format(path: str | Path) -> str:
    """Infer an eval output format from its path and structure."""
    p = Path(path)
    if not p.exists():
        raise InputError(f"{path}: no such file or directory")
    if p.is_dir():
        return "harbor"
    suf = p.suffix.lower()
    if suf == ".eval":
        return "inspect"
    if suf == ".csv":
        return "csv"
    if suf == ".xml":
        try:
            root = ET.parse(p).getroot()
        except ET.ParseError as e:
            raise InputError(f"{path}: invalid XML ({e})") from e
        tag = root.tag.split("}", 1)[-1].lower()
        if tag in ("testsuites", "testsuite"):
            return "junit"
        raise InputError(
            f"{path}: XML root <{root.tag}> is not a JUnit report (<testsuites> or <testsuite>)"
        )
    with open(p, "rb") as fh:
        head = fh.read(4)
    if head == b"PK\x03\x04":
        return "inspect"
    if suf in (".jsonl", ".ndjson"):
        for line in _read_text(p).splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                return "jsonl"
            if isinstance(obj, dict) and "testIdx" in obj and (
                "gradingResult" in obj or "promptIdx" in obj
            ):
                return "promptfoo"
            return "jsonl"
        return "jsonl"
    if suf == ".json":
        raw = _read_json(p)
        if isinstance(raw, list):
            return "jsonl"
        if isinstance(raw, dict):
            res = raw.get("results")
            if isinstance(res, dict) and isinstance(res.get("tests"), list):
                return "ctrf"
            if isinstance(raw.get("samples"), list) and ("eval" in raw or "version" in raw):
                return "inspect"
            if (isinstance(res, dict) and isinstance(res.get("results"), list)) or "evalId" in raw:
                return "promptfoo"
            if isinstance(raw.get("stats"), dict) and isinstance(raw["stats"].get("evals"), dict):
                return "harbor"
        raise InputError(f"{path}: cannot detect eval format; pass --format explicitly")
    raise InputError(f"{path}: unrecognized extension {suf!r}; pass --format explicitly")


# ----------------------------------------------------------- format loaders


def _load_jsonl(path: Path, scorer: str | None) -> dict[str, EvalScore]:
    text = _read_text(path).strip()
    if not text:
        return {}
    rows: list[tuple[str, Any]] = []
    if path.suffix.lower() == ".json":
        raw = _read_json(path)
        if not isinstance(raw, list):
            raise InputError(f"{path}: expected a JSON array of task score objects")
        rows = [(f"{path}[{i}]", r) for i, r in enumerate(raw)]
    else:
        for ln, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError as e:
                raise InputError(f"{path}:{ln} is not valid JSON ({e})") from e
            rows.append((f"{path}:{ln}", obj))

    out: dict[str, EvalScore] = {}
    for where, obj in rows:
        if not isinstance(obj, dict):
            raise InputError(f"{where}: expected a JSON object")
        tid = obj.get("id")
        if tid is None or tid == "":
            tid = obj.get("task_id") or obj.get("case_id")
        if tid is None or tid == "":
            raise InputError(f"{where}: record has no 'id'")
        tid = str(tid)
        if tid in out:
            raise InputError(f"{path}: duplicate task id {tid!r}")

        raw_score: Any = None
        found = False
        if scorer is not None:
            for bag_key in ("scores", "metrics", "namedScores"):
                bag = obj.get(bag_key)
                if isinstance(bag, Mapping) and scorer in bag:
                    raw_score = bag[scorer]
                    found = True
                    break
            if not found and scorer in obj:
                raw_score = obj[scorer]
                found = True
            if not found:
                avail = sorted(
                    {
                        k
                        for bk in ("scores", "metrics", "namedScores")
                        if isinstance(obj.get(bk), Mapping)
                        for k in obj[bk]
                    }
                )
                hint = f" (available: {', '.join(avail)})" if avail else ""
                raise InputError(f"{where}: task {tid!r} has no scorer {scorer!r}{hint}")
        trials_tuple: tuple[float, ...] = ()
        if scorer is None and isinstance(obj.get("trials"), list):
            raw_trials = obj["trials"]
            if not raw_trials:
                raise InputError(f"{where}: task {tid!r} has an empty 'trials' list")
            t_vals = [
                _coerce_score(tv, f"{where} (task {tid!r}, trial {ti})", allow_bool_strings=True)
                for ti, tv in enumerate(raw_trials)
            ]
            trials_tuple = tuple(t_vals) if len(t_vals) > 1 else ()
            score = sum(t_vals) / len(t_vals)
        else:
            if not found:
                for key in ("score", "reward", "passed", "pass", "success"):
                    if key in obj and obj[key] is not None:
                        raw_score = obj[key]
                        found = True
                        break
                if not found and isinstance(obj.get("scores"), Mapping):
                    bag = obj["scores"]
                    if len(bag) == 1:
                        raw_score = next(iter(bag.values()))
                        found = True
                    elif len(bag) > 1:
                        raise InputError(
                            f"{where}: multiple scorers ({', '.join(sorted(bag))}); pass --scorer"
                        )
                if not found:
                    raise InputError(f"{where}: task {tid!r} has no 'score' or 'passed' field")

            if isinstance(raw_score, Mapping) and "value" in raw_score:
                raw_score = raw_score["value"]
            if isinstance(raw_score, list):
                if not raw_score:
                    raise InputError(f"{where}: task {tid!r} has an empty trial score list")
                t_vals = [
                    _coerce_score(tv, f"{where} (task {tid!r}, trial {ti})", allow_bool_strings=True)
                    for ti, tv in enumerate(raw_score)
                ]
                trials_tuple = tuple(t_vals) if len(t_vals) > 1 else ()
                score = sum(t_vals) / len(t_vals)
            else:
                score = _coerce_score(raw_score, f"{where} (task {tid!r})", allow_bool_strings=True)

        tags: dict[str, Any] = {}
        for tkey in ("tags", "features"):
            if tkey in obj and obj[tkey] is not None:
                if not isinstance(obj[tkey], Mapping):
                    raise InputError(f"{where}: {tkey!r} must be a JSON object")
                tags.update(_scalar_tags(obj[tkey]))
        if not tags and isinstance(obj.get("metadata"), Mapping):
            tags.update(_scalar_tags(obj["metadata"]))
        meta = normalize_telemetry(obj, f"{where} (task {tid!r})")
        out[tid] = EvalScore(
            id=tid,
            score=score,
            tags=tags,
            cost_usd=meta.get("cost_usd"),
            latency_ms=meta.get("latency_ms"),
            violations=tuple(meta.get("violations") or ()),
            trials=trials_tuple,
        )
    return out


def _load_csv(path: Path, scorer: str | None) -> dict[str, EvalScore]:
    with io.StringIO(_read_text(path, encoding="utf-8-sig"), newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return {}
        fields = list(reader.fieldnames)
        id_col = next((c for c in ("id", "task_id", "case_id") if c in fields), None)
        if id_col is None:
            raise InputError(f"{path}: CSV must have an 'id', 'task_id', or 'case_id' column")
        if scorer is not None:
            if scorer not in fields:
                raise InputError(f"{path}: CSV has no column {scorer!r} (columns: {', '.join(fields)})")
            score_col = scorer
        else:
            score_col = next((c for c in ("score", "reward", "passed", "pass", "success") if c in fields), None)
            if score_col is None:
                raise InputError(f"{path}: CSV has no 'score' or 'passed' column; pass --scorer")

        out: dict[str, EvalScore] = {}
        for ln, row in enumerate(reader, 2):
            tid = (row.get(id_col) or "").strip()
            if not tid:
                raise InputError(f"{path}:{ln}: empty {id_col!r}")
            if tid in out:
                raise InputError(f"{path}: duplicate task id {tid!r}")
            val = row.get(score_col)
            if val is None or val.strip() == "":
                raise InputError(f"{path}:{ln}: task {tid!r} has empty {score_col!r}")
            score = _coerce_score(val, f"{path}:{ln} (task {tid!r})", allow_bool_strings=True)
            tags: dict[str, Any] = {}
            tel_row: dict[str, Any] = {}
            for col in fields:
                if col in (id_col, score_col):
                    continue
                cell = row.get(col)
                if cell is None or cell.strip() == "":
                    continue
                if col in _CSV_TELEMETRY_COLS:
                    tel_row[col] = cell.strip()
                    continue
                tname = col[5:] if col.startswith("tags.") else (col[4:] if col.startswith("tag.") else col)
                if tname:
                    tags[tname] = _coerce_csv_tag(cell)
            meta = normalize_telemetry(tel_row, f"{path}:{ln} (task {tid!r})")
            out[tid] = EvalScore(
                id=tid,
                score=score,
                tags=tags,
                cost_usd=meta.get("cost_usd"),
                latency_ms=meta.get("latency_ms"),
                violations=tuple(meta.get("violations") or ()),
            )
    return out


def _extract_inspect_score(sample: Mapping[str, Any], scorer: str | None, where: str) -> float:
    scores = sample.get("scores")
    if not isinstance(scores, Mapping) or not scores:
        single = sample.get("score")
        if single is not None and scorer is None:
            val = single.get("value") if isinstance(single, Mapping) else single
            return _coerce_score(val, where, allow_grades=True, allow_bool_strings=True)
        if sample.get("error"):
            raise InputError(f"{where}: sample errored and has no score")
        raise InputError(f"{where}: sample has no scores")

    subkey = None
    if scorer is not None:
        if scorer in scores:
            entry = scores[scorer]
        elif "." in scorer and scorer.split(".", 1)[0] in scores:
            head, subkey = scorer.split(".", 1)
            entry = scores[head]
        else:
            raise InputError(
                f"{where}: scorer {scorer!r} not found (available: {', '.join(sorted(scores))})"
            )
    elif len(scores) == 1:
        entry = next(iter(scores.values()))
    else:
        raise InputError(
            f"{where}: multiple scorers ({', '.join(sorted(scores))}); pass --scorer"
        )

    val = entry.get("value") if isinstance(entry, Mapping) else entry
    if isinstance(val, Mapping):
        if subkey is not None:
            if subkey not in val:
                raise InputError(
                    f"{where}: score subkey {subkey!r} not found (available: {', '.join(sorted(val))})"
                )
            val = val[subkey]
        elif len(val) == 1:
            val = next(iter(val.values()))
        else:
            raise InputError(
                f"{where}: composite score has keys {', '.join(sorted(val))}; pass --scorer <name>.<key>"
            )
    return _coerce_score(val, where, allow_grades=True, allow_bool_strings=True)


_ZIP_ZSTANDARD = 93
_PROMPTFOO_RUNTIME_VARS = frozenset({"__evalId", "__evalStepId", "__repeatIndex"})


def _decompress_zstd(raw: bytes, where: str) -> bytes:
    """Decompress a Zstandard frame using Python 3.14+ stdlib or zstandard/backports."""
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]
    except ImportError:
        stdlib_zstd = None
    if stdlib_zstd is not None:
        try:
            return stdlib_zstd.decompress(raw)
        except Exception as e:
            raise InputError(f"{where}: corrupt Zstandard stream ({e})") from e
    try:
        import zstandard

        try:
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as reader:
                return reader.read()
        except Exception as e:
            raise InputError(f"{where}: corrupt Zstandard stream ({e})") from e
    except ImportError:
        pass
    for mod_name in ("backports.zstd", "pyzstd"):
        try:
            mod = __import__(mod_name, fromlist=["decompress"])
            return mod.decompress(raw)
        except ImportError:
            continue
        except Exception as e:
            raise InputError(f"{where}: corrupt Zstandard stream ({e})") from e
    raise InputError(
        f"{where}: Inspect .eval archive uses Zstandard compression (ZIP method 93), "
        "which requires the 'zstandard' package on Python < 3.14 "
        "(pip install zstandard, or export with 'inspect eval --log-format json')"
    )


def _zip_decompress_errors() -> tuple[type[BaseException], ...]:
    errs: list[type[BaseException]] = [
        zipfile.BadZipFile,
        zlib.error,
        lzma.LZMAError,
        EOFError,
        ValueError,
        OSError,
    ]
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]

        zerr = getattr(stdlib_zstd, "ZstdError", None)
        if isinstance(zerr, type) and issubclass(zerr, BaseException):
            errs.append(zerr)
    except ImportError:
        pass
    return tuple(errs)


def _read_zip_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo, path: Path) -> bytes:
    where = f"{path}:{info.filename}"
    try:
        return zf.read(info)
    except NotImplementedError as e:
        if info.compress_type != _ZIP_ZSTANDARD:
            raise InputError(
                f"{where}: unsupported ZIP compression method {info.compress_type} ({e})"
            ) from e
    except _zip_decompress_errors() as e:
        raise InputError(f"{where}: corrupt Inspect .eval entry ({e})") from e

    # Python < 3.14 stdlib zipfile raises NotImplementedError on ZIP method 93
    # (Zstandard, Inspect AI's default). Read the compressed payload directly
    # using the central-directory offset/size and verify CRC32 after decoding.
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        local_hdr = fh.read(30)
        if len(local_hdr) < 30:
            raise InputError(f"{where}: truncated ZIP local file header")
        sig, *_, name_len, extra_len = struct.unpack("<4s5H3I2H", local_hdr)
        if sig != b"PK\x03\x04":
            raise InputError(f"{where}: invalid ZIP local file header")
        fh.seek(info.header_offset + 30 + name_len + extra_len)
        compressed = fh.read(info.compress_size)
        if len(compressed) != info.compress_size:
            raise InputError(f"{where}: truncated Zstandard entry payload")
    data = _decompress_zstd(compressed, where)
    if (zlib.crc32(data) & 0xFFFFFFFF) != info.CRC:
        raise InputError(f"{where}: CRC-32 mismatch after Zstandard decompression")
    return data


def _load_inspect(path: Path, scorer: str | None) -> dict[str, EvalScore]:
    samples: list[dict[str, Any]] = []
    status: str | None = None

    with open(path, "rb") as fh:
        is_zip = fh.read(4) == b"PK\x03\x04"

    if is_zip:
        try:
            zf = zipfile.ZipFile(path, "r")
        except zipfile.BadZipFile as e:
            raise InputError(f"{path}: corrupt Inspect .eval archive ({e})") from e
        with zf:
            # Inspect appends re-logged samples to the zip; last entry per filename wins
            unique = {info.filename: info for info in zf.infolist()}
            if "header.json" in unique:
                raw_hdr = _read_zip_entry(zf, unique["header.json"], path)
                try:
                    header = json.loads(raw_hdr.decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as e:
                    raise InputError(f"{path}: corrupt header.json ({e})") from e
                if not isinstance(header, Mapping):
                    raise InputError(f"{path}: corrupt header.json (expected a JSON object)")
                status = header.get("status")
            for fname, info in sorted(unique.items()):
                if fname.startswith("samples/") and fname.endswith(".json"):
                    raw_sample = _read_zip_entry(zf, info, path)
                    try:
                        samples.append(json.loads(raw_sample.decode("utf-8")))
                    except (ValueError, UnicodeDecodeError) as e:
                        raise InputError(f"{path}:{fname}: corrupt sample JSON ({e})") from e
    else:
        raw = _read_json(path)
        if not isinstance(raw, dict) or not isinstance(raw.get("samples"), list):
            raise InputError(f"{path}: not an Inspect AI log (missing 'samples' list)")
        status = raw.get("status")
        samples = raw["samples"]

    if status in ("error", "cancelled", "started"):
        raise InputError(
            f"{path}: Inspect log status is {status!r}; refusing to gate an incomplete run"
        )

    # Track (id, epoch) to refuse duplicate entries while averaging multi-epoch
    # repetitions into one per-case score so cases remain the sampling unit.
    seen_epochs: set[tuple[str, Any]] = set()
    by_id: dict[str, list[float]] = {}
    costs_by_id: dict[str, list[float]] = {}
    lats_by_id: dict[str, list[float]] = {}
    viols_by_id: dict[str, list[str]] = {}
    tags_by_id: dict[str, dict[str, Any]] = {}
    for i, s in enumerate(samples):
        if not isinstance(s, Mapping):
            raise InputError(f"{path}: sample {i} is not a JSON object")
        sid = s.get("id")
        if sid is None or sid == "":
            raise InputError(f"{path}: sample {i} has no 'id'")
        tid = str(sid)
        epoch = s.get("epoch", 1)
        key = (tid, epoch)
        if key in seen_epochs:
            raise InputError(f"{path}: duplicate sample id {tid!r} at epoch {epoch!r}")
        seen_epochs.add(key)
        score = _extract_inspect_score(s, scorer, f"{path} (sample {tid!r})")
        by_id.setdefault(tid, []).append(score)
        smeta = s.get("metadata") if isinstance(s.get("metadata"), Mapping) else {}
        tel_src: dict[str, Any] = dict(smeta)
        if isinstance(s.get("total_time"), int | float) and not isinstance(s.get("total_time"), bool):
            tel_src.setdefault("latency_ms", float(s["total_time"]) * 1000.0)
        tel = normalize_telemetry(tel_src, f"{path} (sample {tid!r})")
        if "cost_usd" in tel:
            costs_by_id.setdefault(tid, []).append(tel["cost_usd"])
        if "latency_ms" in tel:
            lats_by_id.setdefault(tid, []).append(tel["latency_ms"])
        if "violations" in tel:
            viols_by_id.setdefault(tid, []).extend(tel["violations"])
        if tid not in tags_by_id:
            tags_by_id[tid] = _scalar_tags(smeta)

    return {
        tid: EvalScore(
            id=tid,
            score=sum(vals) / len(vals),
            tags=tags_by_id[tid],
            cost_usd=(
                sum(costs_by_id[tid]) / len(vals)
                if len(costs_by_id.get(tid, ())) == len(vals)
                else None
            ),
            latency_ms=(
                sum(lats_by_id[tid]) / len(vals)
                if len(lats_by_id.get(tid, ())) == len(vals)
                else None
            ),
            violations=tuple(dict.fromkeys(viols_by_id.get(tid, ()))),
            trials=tuple(vals) if len(vals) > 1 else (),
        )
        for tid, vals in by_id.items()
    }


def _positive_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return val
    return None


def _promptfoo_case_fingerprint(
    row: Mapping[str, Any], tc: Mapping[str, Any], tc_meta: Mapping[str, Any]
) -> str | None:
    """Canonical test-case identity across promptfoo --repeat iterations when
    no explicit metadata.id / testCase.id was provided.

    Includes all stable testCase fields (including options such as prefix/suffix/
    transform/threshold, excluding repeat bookkeeping) so distinct configured
    tests are never merged.
    """
    desc = tc.get("description") if tc.get("description") not in (None, "") else row.get("description")
    raw_vars = row.get("vars") if isinstance(row.get("vars"), Mapping) else tc.get("vars")
    vars_clean = (
        {k: v for k, v in raw_vars.items() if k not in _PROMPTFOO_RUNTIME_VARS}
        if isinstance(raw_vars, Mapping)
        else {}
    )
    tc_assert = tc.get("assert")
    tc_meta_clean = {k: v for k, v in tc_meta.items() if k != "repeatIndex"}
    tc_opts_raw = tc.get("options") if isinstance(tc.get("options"), Mapping) else {}
    tc_opts_clean = {k: v for k, v in tc_opts_raw.items() if k != "repeat"}
    tc_extra = {
        k: v
        for k, v in tc.items()
        if k not in ("id", "description", "vars", "assert", "metadata", "options")
    }
    if (
        desc in (None, "")
        and not vars_clean
        and not tc_assert
        and not tc_meta_clean
        and not tc_opts_clean
        and not tc_extra
    ):
        return None
    payload = {
        "description": desc,
        "vars": vars_clean,
        "assert": tc_assert,
        "metadata": tc_meta_clean,
        "options": tc_opts_clean,
        "extra": tc_extra,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _promptfoo_arm_sig(row: Mapping[str, Any]) -> tuple[Any, Any]:
    prov_raw = row.get("provider")
    prov_id = prov_raw.get("id") if isinstance(prov_raw, Mapping) else prov_raw
    return (row.get("promptIdx"), prov_id)


def _promptfoo_row_repeat_index(
    row: Mapping[str, Any],
    tc: Mapping[str, Any],
    tc_meta: Mapping[str, Any],
    row_meta: Mapping[str, Any],
) -> Any:
    for val in (
        row.get("repeatIndex"),
        row_meta.get("repeatIndex"),
        tc_meta.get("repeatIndex"),
    ):
        if val is not None:
            return val
    for mapping in (row.get("vars"), tc.get("vars")):
        if isinstance(mapping, Mapping) and mapping.get("__repeatIndex") is not None:
            return mapping["__repeatIndex"]
    return None


def _load_promptfoo(path: Path, scorer: str | None) -> dict[str, EvalScore]:
    rows: list[tuple[str, Any]] = []
    global_repeat = 1
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        for ln, line in enumerate(_read_text(path).splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append((f"{path}:{ln}", json.loads(line)))
            except ValueError as e:
                raise InputError(f"{path}:{ln}: not valid JSON ({e})") from e
    else:
        raw = _read_json(path)
        if isinstance(raw, dict):
            rt = raw.get("runtimeOptions") if isinstance(raw.get("runtimeOptions"), Mapping) else {}
            cfg = raw.get("config") if isinstance(raw.get("config"), Mapping) else {}
            eopts = cfg.get("evaluateOptions") if isinstance(cfg.get("evaluateOptions"), Mapping) else {}
            copts = cfg.get("commandLineOptions") if isinstance(cfg.get("commandLineOptions"), Mapping) else {}
            for cand_rep in (rt.get("repeat"), eopts.get("repeat"), copts.get("repeat")):
                parsed_rep = _positive_int(cand_rep)
                if parsed_rep is not None:
                    global_repeat = max(global_repeat, parsed_rep)
            inner = raw.get("results")
            if isinstance(inner, dict) and isinstance(inner.get("results"), list):
                items = inner["results"]
            elif isinstance(inner, list):
                items = inner
            else:
                raise InputError(f"{path}: not a promptfoo JSON output (missing results.results)")
        elif isinstance(raw, list):
            items = raw
        else:
            raise InputError(f"{path}: not a promptfoo JSON output")
        rows = [(f"{path}[{i}]", r) for i, r in enumerate(items)]

    # Group promptfoo --repeat rows by canonical testCase identity only when
    # explicit repeat metadata is present; without repeat evidence, distinct
    # testIdx values remain distinct tasks so identically configured tests are
    # never silently merged.
    parsed_rows: list[
        tuple[str, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], str | None, int, str | None]
    ] = []
    seen_repeat_indices: set[str] = set()
    has_positive_repeat_index = False
    idx_counts: dict[tuple[tuple[Any, Any], Any], int] = {}
    for where, row in rows:
        if not isinstance(row, Mapping):
            raise InputError(f"{where}: expected a JSON object")
        tc = row.get("testCase") if isinstance(row.get("testCase"), Mapping) else {}
        tc_meta = tc.get("metadata") if isinstance(tc.get("metadata"), Mapping) else {}
        tc_opts = tc.get("options") if isinstance(tc.get("options"), Mapping) else {}
        row_meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        row_repeat = _positive_int(tc_opts.get("repeat")) or global_repeat
        raw_ridx = _promptfoo_row_repeat_index(row, tc, tc_meta, row_meta)
        if isinstance(raw_ridx, int) and not isinstance(raw_ridx, bool) and raw_ridx > 0:
            has_positive_repeat_index = True
        ridx_key = (
            json.dumps(raw_ridx, sort_keys=True, separators=(",", ":"), default=str)
            if raw_ridx is not None
            else None
        )
        if ridx_key is not None:
            seen_repeat_indices.add(ridx_key)
        if row.get("testIdx") is not None:
            idx_key = (_promptfoo_arm_sig(row), row["testIdx"])
            idx_counts[idx_key] = idx_counts.get(idx_key, 0) + 1
        explicit_id = tc_meta.get("id")
        if explicit_id is None or explicit_id == "":
            explicit_id = tc.get("id")
        fp = (
            None
            if (explicit_id is not None and explicit_id != "")
            else _promptfoo_case_fingerprint(row, tc, tc_meta)
        )
        parsed_rows.append((where, row, tc, tc_meta, fp, row_repeat, ridx_key))

    has_multi_repeat_index = len(seen_repeat_indices) > 1 or has_positive_repeat_index
    fp_has_repeat: dict[tuple[tuple[Any, Any], str], bool] = {}
    fp_has_non_repeat: dict[tuple[tuple[Any, Any], str], bool] = {}
    fp_row_counts: dict[tuple[tuple[Any, Any], str], int] = {}
    fp_expected_repeat: dict[tuple[tuple[Any, Any], str], int] = {}
    fp_repeat_indices: dict[tuple[tuple[Any, Any], str], list[str]] = {}
    for _, row, _, _, fp, row_repeat, ridx_key in parsed_rows:
        if fp is None:
            continue
        key = (_promptfoo_arm_sig(row), fp)
        row_has_repeat = (row_repeat > 1) or (has_multi_repeat_index and ridx_key is not None)
        if row_has_repeat:
            fp_has_repeat[key] = True
        else:
            fp_has_non_repeat[key] = True
        fp_row_counts[key] = fp_row_counts.get(key, 0) + 1
        fp_expected_repeat[key] = max(fp_expected_repeat.get(key, 1), row_repeat)
        if ridx_key is not None:
            fp_repeat_indices.setdefault(key, []).append(ridx_key)

    for key, is_rep in fp_has_repeat.items():
        if not is_rep:
            continue
        if fp_has_non_repeat.get(key):
            raise InputError(
                f"{path}: ambiguous repeated promptfoo test case (mixed repeat metadata); "
                "set a unique testCase.metadata.id on each configured test"
            )
        exp = fp_expected_repeat[key]
        count = fp_row_counts[key]
        if exp > 1 and count > exp:
            raise InputError(
                f"{path}: ambiguous repeated promptfoo test case ({count} rows for repeat={exp}); "
                "set a unique testCase.metadata.id on each configured test"
            )
        ridxs = fp_repeat_indices.get(key, [])
        if len(ridxs) != len(set(ridxs)):
            raise InputError(
                f"{path}: ambiguous repeated promptfoo test case "
                "(duplicate repeatIndex across identical test cases); "
                "set a unique testCase.metadata.id on each configured test"
            )

    by_id: dict[str, list[float]] = {}
    arm_by_id: dict[str, tuple[Any, Any]] = {}
    tags_by_id: dict[str, dict[str, Any]] = {}
    costs_by_id: dict[str, list[float]] = {}
    lats_by_id: dict[str, list[float]] = {}
    viols_by_id: dict[str, list[str]] = {}
    for where, row, tc, tc_meta, fp, row_repeat, ridx_key in parsed_rows:
        # Prefer explicit stable user IDs; when repeat metadata is present and
        # metadata.id was omitted, group repeats by canonical testCase identity
        # instead of silently inflating task count n.
        row_has_repeat = (row_repeat > 1) or (has_multi_repeat_index and ridx_key is not None)
        tid: Any = tc_meta.get("id")
        if tid is None or tid == "":
            tid = tc.get("id")
        if tid is None or tid == "":
            if row_has_repeat and fp is not None:
                h = hashlib.sha256(fp.encode("utf-8")).hexdigest()[:10]
                desc = (
                    tc.get("description")
                    if tc.get("description") not in (None, "")
                    else row.get("description")
                )
                tid = f"{str(desc)[:60]} [{h[:6]}]" if desc not in (None, "") else f"case-{h}"
            elif row_has_repeat:
                raw_idx = row.get("testIdx")
                if (
                    isinstance(raw_idx, int)
                    and not isinstance(raw_idx, bool)
                    and idx_counts.get((_promptfoo_arm_sig(row), raw_idx), 0) > 1
                ):
                    tid = f"test-{raw_idx}"
                elif (
                    row_repeat > 1
                    and isinstance(raw_idx, int)
                    and not isinstance(raw_idx, bool)
                ):
                    tid = f"test-{raw_idx // row_repeat}"
                else:
                    raise InputError(
                        f"{where}: repeated promptfoo row has no identifiable task fingerprint "
                        "(empty testCase); set a unique testCase.metadata.id on each configured test "
                        "or export JSON with top-level repeat metadata"
                    )
            elif row.get("testIdx") is not None:
                tid = f"test-{row['testIdx']}"
            else:
                tid = tc.get("description") or row.get("description") or row.get("id")
        if tid is None or tid == "":
            raise InputError(f"{where}: promptfoo row has no identifiable task id")
        tid = str(tid)
        arm_sig = _promptfoo_arm_sig(row)
        if tid in arm_by_id and arm_by_id[tid] != arm_sig:
            raise InputError(
                f"{path}: duplicate task id {tid!r} "
                "(export one prompt/provider per file so runs pair cleanly)"
            )
        arm_by_id[tid] = arm_sig

        gr = row.get("gradingResult") if isinstance(row.get("gradingResult"), Mapping) else {}
        gr_meta = gr.get("metadata") if isinstance(gr.get("metadata"), Mapping) else {}
        if row.get("failureReason") == 2 or gr_meta.get("graderError") is True:
            raise InputError(f"{where}: task {tid!r} had an evaluation/grader error")

        raw_score: Any = None
        if scorer is not None:
            named = row.get("namedScores") if isinstance(row.get("namedScores"), Mapping) else {}
            gr_named = gr.get("namedScores") if isinstance(gr.get("namedScores"), Mapping) else {}
            merged_named = {**gr_named, **named}
            if scorer not in merged_named:
                avail = ", ".join(sorted(merged_named)) or "none"
                raise InputError(
                    f"{where}: task {tid!r} has no namedScore {scorer!r} (available: {avail})"
                )
            raw_score = merged_named[scorer]
        else:
            if row.get("score") is not None:
                raw_score = row["score"]
            elif gr.get("score") is not None:
                raw_score = gr["score"]
            elif row.get("success") is not None:
                raw_score = row["success"]
            elif row.get("pass") is not None:
                raw_score = row["pass"]
            else:
                raise InputError(f"{where}: task {tid!r} has no score or pass/success field")

        score = _coerce_score(raw_score, f"{where} (task {tid!r})", allow_bool_strings=True)
        tags: dict[str, Any] = {}
        tags.update(_scalar_tags(row.get("vars")))
        tags.update(_scalar_tags(row.get("metadata")))
        tags.update(_scalar_tags(tc_meta))
        tags.pop("id", None)
        tel_src: dict[str, Any] = {}
        if isinstance(row.get("metadata"), Mapping):
            tel_src.update(row["metadata"])
        if row.get("cost") is not None:
            tel_src["cost_usd"] = row["cost"]
        if row.get("latencyMs") is not None:
            tel_src["latency_ms"] = row["latencyMs"]
        tel = normalize_telemetry(tel_src, f"{where} (task {tid!r})")
        by_id.setdefault(tid, []).append(score)
        if tid not in tags_by_id:
            tags_by_id[tid] = tags
        if "cost_usd" in tel:
            costs_by_id.setdefault(tid, []).append(tel["cost_usd"])
        if "latency_ms" in tel:
            lats_by_id.setdefault(tid, []).append(tel["latency_ms"])
        if "violations" in tel:
            viols_by_id.setdefault(tid, []).extend(tel["violations"])
    return {
        tid: EvalScore(
            id=tid,
            score=sum(vals) / len(vals),
            tags=tags_by_id[tid],
            cost_usd=(
                sum(costs_by_id[tid]) / len(vals)
                if len(costs_by_id.get(tid, ())) == len(vals)
                else None
            ),
            latency_ms=(
                sum(lats_by_id[tid]) / len(vals)
                if len(lats_by_id.get(tid, ())) == len(vals)
                else None
            ),
            violations=tuple(dict.fromkeys(viols_by_id.get(tid, ()))),
            trials=tuple(vals) if len(vals) > 1 else (),
        )
        for tid, vals in by_id.items()
    }


def _pick_reward(rewards: Any, scorer: str | None, where: str) -> float:
    if isinstance(rewards, Mapping):
        if not rewards:
            raise InputError(f"{where}: empty rewards object")
        if scorer is not None:
            if scorer not in rewards:
                raise InputError(
                    f"{where}: reward {scorer!r} not found (available: {', '.join(sorted(rewards))})"
                )
            val = rewards[scorer]
        elif "reward" in rewards:
            val = rewards["reward"]
        elif len(rewards) == 1:
            val = next(iter(rewards.values()))
        else:
            raise InputError(
                f"{where}: multiple rewards ({', '.join(sorted(rewards))}); pass --scorer"
            )
        return _coerce_score(val, where)
    if scorer is not None:
        raise InputError(f"{where}: single scalar reward cannot select --scorer {scorer!r}")
    return _coerce_score(rewards, where)


def _load_harbor_dir(path: Path, scorer: str | None) -> dict[str, EvalScore]:
    by_id: dict[str, list[float]] = {}
    costs_by_id: dict[str, list[float]] = {}
    lats_by_id: dict[str, list[float]] = {}
    viols_by_id: dict[str, list[str]] = {}
    tags_by_id: dict[str, dict[str, Any]] = {}
    found_any = False

    for child in sorted(path.iterdir()):
        if not child.is_dir():
            continue
        trial_res = child / "result.json"
        vdir = child / "verifier"
        if not trial_res.is_file() and not vdir.is_dir():
            continue
        found_any = True

        tid = _strip_harbor_trial_suffix(child.name)
        tags: dict[str, Any] = {}
        score: float | None = None
        tel: dict[str, Any] = {}

        if trial_res.is_file():
            data = _read_json(trial_res)
            if not isinstance(data, Mapping):
                raise InputError(f"{trial_res}: expected a JSON object")
            if data.get("task_name"):
                tid = str(data["task_name"])
            elif data.get("task_id"):
                tid = str(data["task_id"])
            vr = data.get("verifier_result")
            rewards = vr.get("rewards") if isinstance(vr, Mapping) else data.get("rewards")
            if rewards is not None:
                score = _pick_reward(rewards, scorer, str(trial_res))
            elif data.get("exception_info"):
                raise InputError(f"{trial_res}: trial errored with no verifier reward")
            tags.update(_scalar_tags(data.get("task_metadata") or data.get("metadata")))
            tel_src: dict[str, Any] = dict(data)
            ar = data.get("agent_result")
            if isinstance(ar, Mapping) and isinstance(ar.get("metadata"), Mapping):
                tel_src.update(ar["metadata"])
            if isinstance(data.get("duration_sec"), int | float) and not isinstance(
                data.get("duration_sec"), bool
            ):
                tel_src.setdefault("latency_ms", float(data["duration_sec"]) * 1000.0)
            tel = normalize_telemetry(tel_src, str(trial_res))

        if score is None and (vdir / "reward.json").is_file():
            rjson = _read_json(vdir / "reward.json")
            score = _pick_reward(rjson, scorer, str(vdir / "reward.json"))
        elif score is None and (vdir / "reward.txt").is_file():
            if scorer is not None and scorer != "reward":
                raise InputError(
                    f"{vdir / 'reward.txt'}: plain reward.txt has no named metric {scorer!r}"
                )
            txt = _read_text(vdir / "reward.txt").strip()
            if not txt:
                raise InputError(f"{vdir / 'reward.txt'}: empty reward file")
            score = _coerce_score(txt, str(vdir / "reward.txt"))
        elif score is None and (vdir / "ctrf.json").is_file():
            tests = _load_ctrf(vdir / "ctrf.json", scorer=scorer)
            if not tests:
                raise InputError(f"{vdir / 'ctrf.json'}: no executed tests")
            score = sum(t.score for t in tests.values()) / len(tests)

        if score is None:
            raise InputError(f"{child}: Harbor trial has no verifier reward")

        by_id.setdefault(tid, []).append(score)
        if "cost_usd" in tel:
            costs_by_id.setdefault(tid, []).append(tel["cost_usd"])
        if "latency_ms" in tel:
            lats_by_id.setdefault(tid, []).append(tel["latency_ms"])
        if "violations" in tel:
            viols_by_id.setdefault(tid, []).extend(tel["violations"])
        if tid not in tags_by_id:
            tags_by_id[tid] = tags

    if not found_any:
        # Fall back to a top-level job result.json inside the directory if present
        top = path / "result.json"
        if top.is_file():
            return _load_harbor_summary(top, scorer)
        raise InputError(f"{path}: no Harbor trial directories or result.json found")

    return {
        tid: EvalScore(
            id=tid,
            score=sum(vals) / len(vals),
            tags=tags_by_id[tid],
            cost_usd=(
                sum(costs_by_id[tid]) / len(vals)
                if len(costs_by_id.get(tid, ())) == len(vals)
                else None
            ),
            latency_ms=(
                sum(lats_by_id[tid]) / len(vals)
                if len(lats_by_id.get(tid, ())) == len(vals)
                else None
            ),
            violations=tuple(dict.fromkeys(viols_by_id.get(tid, ()))),
            trials=tuple(vals) if len(vals) > 1 else (),
        )
        for tid, vals in by_id.items()
    }


def _load_harbor_summary(path: Path, scorer: str | None) -> dict[str, EvalScore]:
    raw = _read_json(path)
    evals = (raw.get("stats") or {}).get("evals") if isinstance(raw, Mapping) else None
    if not isinstance(evals, Mapping) or not evals:
        raise InputError(f"{path}: not a Harbor job result.json (missing stats.evals)")

    by_id: dict[str, list[float]] = {}
    seen_eval: dict[str, str] = {}
    for eval_name, block in evals.items():
        rstats = block.get("reward_stats") if isinstance(block, Mapping) else None
        if not isinstance(rstats, Mapping) or not rstats:
            raise InputError(f"{path}: eval {eval_name!r} has no reward_stats")
        if scorer is not None:
            if scorer not in rstats:
                raise InputError(
                    f"{path}: metric {scorer!r} not in reward_stats "
                    f"(available: {', '.join(sorted(rstats))})"
                )
            bucket_map = rstats[scorer]
        elif "reward" in rstats:
            bucket_map = rstats["reward"]
        elif len(rstats) == 1:
            bucket_map = next(iter(rstats.values()))
        else:
            raise InputError(
                f"{path}: multiple reward metrics ({', '.join(sorted(rstats))}); pass --scorer"
            )
        if not isinstance(bucket_map, Mapping):
            raise InputError(f"{path}: malformed reward_stats buckets")
        block_ids: set[str] = set()
        for score_str, trials in bucket_map.items():
            val = _coerce_score(score_str, f"{path} (reward_stats)")
            if not isinstance(trials, list):
                raise InputError(f"{path}: reward_stats[{score_str!r}] must be a list of trial names")
            for trial_name in trials:
                tid = _strip_harbor_trial_suffix(str(trial_name))
                if tid in seen_eval and seen_eval[tid] != eval_name:
                    raise InputError(
                        f"{path}: task {tid!r} appears in multiple stats.evals blocks "
                        f"({seen_eval[tid]!r} and {eval_name!r}); export one eval per file"
                    )
                block_ids.add(tid)
                by_id.setdefault(tid, []).append(val)
        for tid in block_ids:
            seen_eval[tid] = str(eval_name)

    return {
        tid: EvalScore(
            id=tid,
            score=sum(vals) / len(vals),
            trials=tuple(vals) if len(vals) > 1 else (),
        )
        for tid, vals in by_id.items()
    }


def _load_harbor(path: Path, scorer: str | None) -> dict[str, EvalScore]:
    if path.is_dir():
        return _load_harbor_dir(path, scorer)
    return _load_harbor_summary(path, scorer)


def _load_ctrf(path: Path, scorer: str | None = None) -> dict[str, EvalScore]:
    if scorer is not None:
        raise InputError(f"{path}: CTRF format does not support --scorer or --metric ({scorer!r})")
    raw = _read_json(path)
    tests = (raw.get("results") or {}).get("tests") if isinstance(raw, Mapping) else None
    if not isinstance(tests, list):
        raise InputError(f"{path}: not a CTRF report (missing results.tests)")
    out: dict[str, EvalScore] = {}
    for i, t in enumerate(tests):
        if not isinstance(t, Mapping):
            raise InputError(f"{path}: test entry {i} is not a JSON object")
        status = str(t.get("status", "")).lower()
        if status in ("skipped", "pending"):
            continue
        tid = t.get("id") or t.get("name")
        if not tid:
            raise InputError(f"{path}: test entry {i} has no 'name' or 'id'")
        tid = str(tid)
        if tid in out:
            raise InputError(f"{path}: duplicate test id {tid!r}")
        if status == "passed":
            score = 1.0
        elif status in ("failed", "other"):
            score = 0.0
        else:
            raise InputError(f"{path}: test {tid!r} has unknown CTRF status {status!r}")
        tags: dict[str, Any] = {}
        if isinstance(t.get("suite"), str) and t["suite"]:
            tags["suite"] = t["suite"]
        if isinstance(t.get("filePath"), str) and t["filePath"]:
            tags["file"] = t["filePath"]
        tags.update(_scalar_tags(t.get("extra")))
        tel_src: dict[str, Any] = dict(t.get("extra")) if isinstance(t.get("extra"), Mapping) else {}
        if t.get("duration") is not None:
            tel_src.setdefault("latency_ms", t["duration"])
        tel = normalize_telemetry(tel_src, f"{path} (test {tid!r})")
        out[tid] = EvalScore(
            id=tid,
            score=score,
            tags=tags,
            cost_usd=tel.get("cost_usd"),
            latency_ms=tel.get("latency_ms"),
            violations=tuple(tel.get("violations") or ()),
        )
    return out


def _load_junit(
    path: Path,
    scorer: str | None = None,
    *,
    trials: bool = False,
    time_as_latency: bool = False,
) -> dict[str, EvalScore]:
    """Load a pytest / JUnit XML report (`--junitxml=report.xml`).

    - Pairs tests on ``classname::name`` (or ``name`` when ``classname`` is empty).
    - Maps passing tests to ``1.0`` and ``<failure>`` / ``<error>`` to ``0.0``.
    - Excludes ``<skipped>`` tests (failing closed on mismatched task sets unless
      ``--intersect`` is passed).
    - Repeated ``classname::name`` entries (e.g. pytest reruns) fail closed with
      exit 2 unless ``trials=True`` (``--trials``), in which case repeated entries
      are paired as multi-trial observations.
    - Test ``time`` (seconds) is mapped to ``latency_ms`` ONLY when
      ``time_as_latency=True`` (``--junit-time-as-latency``), because pytest
      ``time`` includes fixture setup/teardown.
    """
    if scorer is not None:
        raise InputError(
            f"{path}: JUnit XML format does not support --scorer or --metric ({scorer!r})"
        )
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise InputError(f"{path}: invalid JUnit XML ({e})") from e

    root_tag = root.tag.split("}", 1)[-1].lower()
    if root_tag == "testsuite":
        suites = [root]
    elif root_tag == "testsuites":
        suites = [el for el in root if el.tag.split("}", 1)[-1].lower() == "testsuite"]
    else:
        raise InputError(
            f"{path}: not a JUnit XML report (root tag is <{root.tag}>, expected <testsuites> or <testsuite>)"
        )

    grouped_scores: dict[str, list[float]] = {}
    grouped_lat: dict[str, list[float]] = {}
    grouped_tags: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()

    for suite in suites:
        suite_name = (suite.attrib.get("name") or "").strip()
        for tc in suite.iter():
            if tc.tag.split("}", 1)[-1].lower() != "testcase":
                continue
            name = (tc.attrib.get("name") or "").strip()
            classname = (tc.attrib.get("classname") or "").strip()
            if not name:
                raise InputError(f"{path}: <testcase> is missing required 'name' attribute")
            tid = f"{classname}::{name}" if classname else name
            if tid in seen_ids and not trials:
                raise InputError(
                    f"{path}: duplicate JUnit testcase {tid!r} (likely pytest reruns); "
                    "pass --trials to treat repeated testcases as multi-trial observations"
                )
            seen_ids.add(tid)

            child_tags = {c.tag.split("}", 1)[-1].lower() for c in tc}
            if "skipped" in child_tags:
                continue

            score = 0.0 if ("failure" in child_tags or "error" in child_tags) else 1.0
            grouped_scores.setdefault(tid, []).append(score)

            if tid not in grouped_tags:
                tags: dict[str, Any] = {}
                if classname:
                    tags["classname"] = classname
                if suite_name:
                    tags["suite"] = suite_name
                grouped_tags[tid] = tags

            if time_as_latency and "time" in tc.attrib:
                raw_t = tc.attrib["time"].strip()
                if raw_t:
                    try:
                        secs = float(raw_t)
                    except ValueError as e:
                        raise InputError(
                            f"{path}: testcase {tid!r} has non-numeric time={raw_t!r}"
                        ) from e
                    if not math.isfinite(secs) or secs < 0.0:
                        raise InputError(
                            f"{path}: testcase {tid!r} has invalid time={raw_t!r}"
                        )
                    grouped_lat.setdefault(tid, []).append(secs * 1000.0)

    out: dict[str, EvalScore] = {}
    for tid, sc_list in grouped_scores.items():
        lat_vals = grouped_lat.get(tid)
        lat_ms = (
            (sum(lat_vals) / len(lat_vals))
            if (lat_vals and len(lat_vals) == len(sc_list))
            else None
        )
        out[tid] = EvalScore(
            id=tid,
            score=sum(sc_list) / len(sc_list),
            tags=grouped_tags.get(tid, {}),
            latency_ms=lat_ms,
            trials=tuple(sc_list) if len(sc_list) > 1 else (),
        )
    return out


def load_eval_run(
    path: str | Path,
    fmt: str = "auto",
    scorer: str | None = None,
    *,
    bounds: tuple[float, float] | str | None = None,
    junit_trials: bool = False,
    junit_time_as_latency: bool = False,
) -> dict[str, EvalScore]:
    """Load per-task scores from a pre-recorded evaluation run.

    Supported formats: ``jsonl`` (also JSON arrays), ``csv``, ``inspect``
    (Inspect AI ``.eval`` zip or ``.json``), ``promptfoo`` (JSON/JSONL),
    ``harbor`` (job directory or ``result.json``), ``ctrf`` (``ctrf.json``),
    and ``junit`` (pytest / JUnit XML).
    With ``fmt="auto"``, the format is inferred from the path and file header.
    """
    if fmt not in SUPPORTED_FORMATS:
        raise InputError(
            f"unknown format {fmt!r}; expected one of {', '.join(SUPPORTED_FORMATS)}"
        )
    norm_bounds = parse_bounds(bounds) if bounds is not None else None
    p = Path(path)
    resolved = detect_format(p) if fmt == "auto" else fmt
    if not p.exists():
        raise InputError(f"{path}: no such file or directory")
    tok = _ACTIVE_BOUNDS.set(norm_bounds)
    try:
        if resolved == "jsonl":
            return _load_jsonl(p, scorer)
        if resolved == "csv":
            return _load_csv(p, scorer)
        if resolved == "inspect":
            return _load_inspect(p, scorer)
        if resolved == "promptfoo":
            return _load_promptfoo(p, scorer)
        if resolved == "harbor":
            return _load_harbor(p, scorer)
        if resolved == "ctrf":
            return _load_ctrf(p, scorer=scorer)
        if resolved == "junit":
            return _load_junit(
                p,
                scorer=scorer,
                trials=junit_trials,
                time_as_latency=junit_time_as_latency,
            )
    finally:
        _ACTIVE_BOUNDS.reset(tok)
    raise InputError(f"unsupported format {resolved!r}")


def load_eval_run_multi(
    path: str | Path,
    *,
    metrics: Sequence[str],
    fmt: str = "auto",
    bounds_by_metric: Mapping[str, tuple[float, float] | None] | None = None,
    junit_trials: bool = False,
    junit_time_as_latency: bool = False,
) -> dict[str, dict[str, EvalScore]]:
    """Load multiple named metrics from a single eval run file."""
    return {
        name: load_eval_run(
            path,
            fmt=fmt,
            scorer=name,
            bounds=(bounds_by_metric or {}).get(name),
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
        for name in metrics
    }


def _build_paired_result_for_metric(
    shared_ids: Sequence[str],
    base_map: Mapping[str, EvalScore],
    cand_map: Mapping[str, EvalScore],
    *,
    pass_k: int | None = None,
    bounds: tuple[float, float] | None = None,
    metric_name: str = "",
) -> PairedResult:
    """Build a PairedResult from two EvalScore maps aligned on `shared_ids`."""
    _ = bounds  # Scores are already validated and rescaled on load
    tasks = [Task(id=tid, tags=dict(base_map[tid].tags)) for tid in shared_ids]
    has_multi = False
    for tid in shared_ids:
        b_ev, c_ev = base_map[tid], cand_map[tid]
        b_len = len(b_ev.trials) if b_ev.trials else 1
        c_len = len(c_ev.trials) if c_ev.trials else 1
        if b_len != c_len:
            raise InputError(
                f"metric {metric_name!r}, task {tid!r} has unequal trial counts "
                f"({b_len} baseline vs {c_len} candidate)"
            )
        if b_len > 1:
            has_multi = True
    if has_multi:
        return eval_pair_trials(
            tasks,
            lambda t: (
                base_map[t.id].trials if base_map[t.id].trials else (base_map[t.id].score,),
                cand_map[t.id].trials if cand_map[t.id].trials else (cand_map[t.id].score,),
            ),
            k=pass_k,
        )
    return eval_pair(tasks, lambda t: (base_map[t.id].score, cand_map[t.id].score))


# ------------------------------------------------------- offline comparison


def _normalize_run_input(
    src: str | Path | Mapping[str, float | EvalScore],
    fmt: str,
    scorer: str | None,
    label: str,
    *,
    bounds: tuple[float, float] | None = None,
    junit_trials: bool = False,
    junit_time_as_latency: bool = False,
) -> dict[str, EvalScore]:
    if isinstance(src, str | Path):
        return load_eval_run(
            src,
            fmt=fmt,
            scorer=scorer,
            bounds=bounds,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
    if isinstance(src, Mapping):
        tok = _ACTIVE_BOUNDS.set(bounds)
        try:
            out: dict[str, EvalScore] = {}
            for k, v in src.items():
                tid = str(k)
                if isinstance(v, EvalScore):
                    score = _coerce_score(v.score, f"{label} (task {tid!r})")
                    t_vals = tuple(
                        _coerce_score(tv, f"{label} (task {tid!r})") for tv in v.trials
                    ) if len(v.trials) > 1 else ()
                    out[tid] = EvalScore(
                        id=tid,
                        score=score,
                        tags=dict(v.tags),
                        cost_usd=v.cost_usd,
                        latency_ms=v.latency_ms,
                        violations=tuple(v.violations),
                        trials=t_vals,
                    )
                elif isinstance(v, Mapping):
                    t_vals = ()
                    if isinstance(v.get("trials"), list):
                        if not v["trials"]:
                            raise InputError(f"{label} (task {tid!r}): 'trials' must be non-empty")
                        coerced = [
                            _coerce_score(tv, f"{label} (task {tid!r})", allow_bool_strings=True)
                            for tv in v["trials"]
                        ]
                        t_vals = tuple(coerced) if len(coerced) > 1 else ()
                        score = sum(coerced) / len(coerced)
                    else:
                        raw_s = next(
                            (v[key] for key in ("score", "reward", "passed", "pass", "success") if key in v and v[key] is not None),
                            None,
                        )
                        if raw_s is None:
                            raise InputError(f"{label} (task {tid!r}): mapping has no 'score' or 'passed' field")
                        score = _coerce_score(raw_s, f"{label} (task {tid!r})", allow_bool_strings=True)
                    tel = normalize_telemetry(v, f"{label} (task {tid!r})")
                    out[tid] = EvalScore(
                        id=tid,
                        score=score,
                        tags=_scalar_tags(v.get("tags")),
                        cost_usd=tel.get("cost_usd"),
                        latency_ms=tel.get("latency_ms"),
                        violations=tuple(tel.get("violations") or ()),
                        trials=t_vals,
                    )
                else:
                    score = _coerce_score(v, f"{label} (task {tid!r})")
                    out[tid] = EvalScore(id=tid, score=score)
            return out
        finally:
            _ACTIVE_BOUNDS.reset(tok)
    raise InputError(f"{label}: expected a file path or mapping of task_id -> score")


def _pair_deck(
    base: dict[str, EvalScore],
    cand: dict[str, EvalScore],
    tag_map: dict[str, dict[str, Any]],
    *,
    label: str,
    intersect: bool,
) -> tuple[list[Task], dict[str, tuple[float, float]], dict[str, int]]:
    base_ids = set(base)
    cand_ids = set(cand)
    only_base = sorted(base_ids - cand_ids)
    only_cand = sorted(cand_ids - base_ids)
    if (only_base or only_cand) and not intersect:
        parts = []
        if only_base:
            shown = ", ".join(repr(x) for x in only_base[:3])
            parts.append(f"{len(only_base)} only in baseline ({shown})")
        if only_cand:
            shown = ", ".join(repr(x) for x in only_cand[:3])
            parts.append(f"{len(only_cand)} only in candidate ({shown})")
        raise InputError(
            f"{label}: baseline and candidate task sets do not match: "
            + "; ".join(parts)
            + ". Pass --intersect to pair on shared ids only"
        )
    shared = sorted(base_ids & cand_ids)
    if not shared:
        raise InputError(f"{label}: no shared task ids between baseline and candidate")

    tasks: list[Task] = []
    scores: dict[str, tuple[EvalScore, EvalScore]] = {}
    for tid in shared:
        tags: dict[str, Any] = {}
        tags.update(base[tid].tags)
        tags.update(cand[tid].tags)
        if tid in tag_map:
            tags.update(tag_map[tid])
        tasks.append(Task(id=tid, tags=tags, data={}))
        scores[tid] = (base[tid], cand[tid])
    meta = {"paired": len(shared), "only_base": len(only_base), "only_cand": len(only_cand)}
    return tasks, scores, meta


def compare_runs(
    base: str | Path | Mapping[str, float | EvalScore | Mapping[str, Any]],
    cand: str | Path | Mapping[str, float | EvalScore | Mapping[str, Any]],
    *,
    fmt: str = "auto",
    scorer: str | None = None,
    tasks: list[Task] | str | Path | None = None,
    scope: Any = "all",
    probe_base: str | Path | Mapping[str, float | EvalScore | Mapping[str, Any]] | None = None,
    probe_cand: str | Path | Mapping[str, float | EvalScore | Mapping[str, Any]] | None = None,
    reserve_base: str | Path | Mapping[str, float | EvalScore | Mapping[str, Any]] | None = None,
    reserve_cand: str | Path | Mapping[str, float | EvalScore | Mapping[str, Any]] | None = None,
    artifact_id: str | None = None,
    kind: str = "prompt_patch",
    family: str = "",
    mode: str = "superiority",
    margin: float | None = None,
    guardrails: Guardrails | None = None,
    alpha: float = 0.05,
    wealth: float | None = None,
    looks: int = 4,
    items_per_round: int = 24,
    min_n: int = 8,
    seed: int = 0,
    ledger_path: str | Path | None = None,
    ledger_read_only: bool = False,
    fragment_out: dict[str, Any] | None = None,
    pass_k: int | None = None,
    intersect: bool = False,
    multiplicity: str = "alpha_pool",
    metrics: Sequence[MetricSpec | str] | None = None,
    metric_policy: str | None = None,
    bounds: tuple[float, float] | str | None = None,
    strict_panel_disjoint: bool = False,
    junit_trials: bool = False,
    junit_time_as_latency: bool = False,
) -> Decision:
    """Gate two pre-recorded eval runs through GateAdapt's statistical core.

    Accepts file/directory paths (in any supported adapter format) or in-memory
    ``{task_id: score}`` dicts (or ``{metric_name: {task_id: score}}`` dicts
    when ``metrics`` is provided). Uses ``Gate`` (or ``evaluate_multi_metric``
    when ``metrics`` is given) directly, so exact McNemar / sign-flip
    permutation, level-matched CIs, scope filtering, transfer probes, and
    family alpha pools / SAFFRON / e-LOND online FDR behave consistently.
    """
    if (probe_base is None) != (probe_cand is None):
        raise InputError("--probe-base and --probe-cand must be given together")
    if (reserve_base is None) != (reserve_cand is None):
        raise InputError("--reserve-base and --reserve-cand must be given together")

    norm_bounds = parse_bounds(bounds) if bounds is not None else None

    if metrics:
        if scorer is not None:
            raise InputError("cannot combine --scorer with --metric; specify metric names via --metric")
        if mode != "superiority":
            raise InputError(
                f"cannot combine --mode {mode!r} with --metric; "
                "specify per-metric mode via --metric NAME[:superiority|:non-inferior:MARGIN]"
            )
        if margin is not None:
            raise InputError(
                "cannot combine --margin with --metric; "
                "specify per-metric margins via --metric NAME:non-inferior:MARGIN"
            )
        if reserve_base is not None:
            raise InputError("multi-metric gating does not support G2 reserve synthesis (--reserve-base/--reserve-cand)")
        return _compare_runs_multi_metric(
            base,
            cand,
            metrics=metrics,
            metric_policy=metric_policy,
            fmt=fmt,
            tasks=tasks,
            scope=scope,
            probe_base=probe_base,
            probe_cand=probe_cand,
            artifact_id=artifact_id,
            kind=kind,
            family=family,
            guardrails=guardrails,
            alpha=alpha,
            wealth=wealth,
            looks=looks,
            min_n=min_n,
            ledger_path=ledger_path,
            ledger_read_only=ledger_read_only,
            fragment_out=fragment_out,
            pass_k=pass_k,
            intersect=intersect,
            multiplicity=multiplicity,
            bounds=norm_bounds,
            strict_panel_disjoint=strict_panel_disjoint,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
    if metric_policy is not None:
        raise InputError("--metric-policy requires at least one --metric")

    span = (norm_bounds[1] - norm_bounds[0]) if norm_bounds is not None else 1.0
    raw_margin = (0.02 * span) if margin is None else float(margin)
    scaled_margin = raw_margin / span
    norm_mode = str(mode).strip().lower().replace("-", "_")
    if norm_mode == "non_inferior" and (
        not math.isfinite(scaled_margin) or not (MIN_NI_MARGIN <= scaled_margin < 1.0)
    ):
        raise InputError(
            f"non-inferiority margin must be in [{MIN_NI_MARGIN * span:g}, {span:g}) "
            f"for bounds {norm_bounds or (0.0, 1.0)}, got {margin!r}"
        )

    tag_map: dict[str, dict[str, Any]] = {}
    if tasks is not None:
        tlist = load_tasks(tasks) if isinstance(tasks, str | Path) else list(tasks)
        for t in tlist:
            tag_map[t.id] = dict(t.tags)

    dev_base = _normalize_run_input(
        base,
        fmt,
        scorer,
        "baseline",
        bounds=norm_bounds,
        junit_trials=junit_trials,
        junit_time_as_latency=junit_time_as_latency,
    )
    dev_cand = _normalize_run_input(
        cand,
        fmt,
        scorer,
        "candidate",
        bounds=norm_bounds,
        junit_trials=junit_trials,
        junit_time_as_latency=junit_time_as_latency,
    )
    dev_tasks, score_table, dev_meta = _pair_deck(
        dev_base, dev_cand, tag_map, label="dev", intersect=intersect
    )

    probe_tasks: list[Task] | None = None
    probe_meta: dict[str, int] | None = None
    if probe_base is not None and probe_cand is not None:
        pb = _normalize_run_input(
            probe_base,
            fmt,
            scorer,
            "probe baseline",
            bounds=norm_bounds,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
        pc = _normalize_run_input(
            probe_cand,
            fmt,
            scorer,
            "probe candidate",
            bounds=norm_bounds,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
        probe_tasks, probe_scores, probe_meta = _pair_deck(
            pb, pc, tag_map, label="probe", intersect=intersect
        )
        score_table.update(probe_scores)

    reserve_tasks: list[Task] | None = None
    reserve_meta: dict[str, int] | None = None
    if reserve_base is not None and reserve_cand is not None:
        rb = _normalize_run_input(
            reserve_base,
            fmt,
            scorer,
            "reserve baseline",
            bounds=norm_bounds,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
        rc = _normalize_run_input(
            reserve_cand,
            fmt,
            scorer,
            "reserve candidate",
            bounds=norm_bounds,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
        reserve_tasks, reserve_scores, reserve_meta = _pair_deck(
            rb, rc, tag_map, label="reserve", intersect=intersect
        )
        score_table.update(reserve_scores)

    task_trials_map: dict[str, int] = {}
    for tid, (b_ev, c_ev) in score_table.items():
        b_len = len(b_ev.trials) if b_ev.trials else 1
        c_len = len(c_ev.trials) if c_ev.trials else 1
        if b_len != c_len:
            raise InputError(
                f"task {tid!r} has unequal trial counts ({b_len} baseline vs {c_len} candidate); "
                "paired multi-trial comparison requires equal trial counts per task"
            )
        if b_len > 1:
            task_trials_map[tid] = b_len

    call_idx: dict[tuple[str, bool], int] = {}

    def offline_run(task: Task, config: dict) -> float | dict[str, Any]:
        b_ev, c_ev = score_table[task.id]
        is_cand = bool(config.get("__gateadapt_compare__"))
        ev = c_ev if is_cand else b_ev
        if task.id in task_trials_map:
            key = (task.id, is_cand)
            idx = call_idx.get(key, 0)
            call_idx[key] = idx + 1
            t_seq = ev.trials if ev.trials else (ev.score,)
            sc = t_seq[min(idx, len(t_seq) - 1)]
            return ev.to_run_value(score_override=sc)
        return ev.to_run_value()

    cid = artifact_id
    if not cid:
        cid = Path(cand).stem if isinstance(cand, str | Path) else "candidate"
    # Boolean patch value: serializable for ledger status rebuilds, and can
    # never trip G0's string-token leakage check against task ids.
    mut = Mutation(
        id=cid,
        kind=kind,
        patch={"__gateadapt_compare__": True},
        scope=scope,
        family=family,
    )

    if guardrails is not None and guardrails.active:
        def _ev_meta(ev: EvalScore) -> dict[str, Any]:
            m: dict[str, Any] = {}
            if ev.cost_usd is not None:
                m["cost_usd"] = ev.cost_usd
            if ev.latency_ms is not None:
                m["latency_ms"] = ev.latency_ms
            if ev.violations:
                m["violations"] = list(ev.violations)
            return m

        for stage_name, stage_tasks in (
            ("dev", dev_tasks),
            ("probe", probe_tasks),
            ("reserve", reserve_tasks),
        ):
            if not stage_tasks:
                continue
            in_scope = [t for t in stage_tasks if mut.fires(t)]
            stage_pairs = [
                (t.id, _ev_meta(score_table[t.id][0]), _ev_meta(score_table[t.id][1]))
                for t in in_scope
            ]
            validate_telemetry_completeness(guardrails, stage_pairs, stage=stage_name)

    gate = Gate(
        run=offline_run,
        dev=dev_tasks,
        probe=probe_tasks,
        reserve=reserve_tasks,
        draws=1,
        alpha=alpha,
        wealth=wealth,
        looks=looks,
        items_per_round=items_per_round,
        min_n=min_n,
        seed=seed,
        ledger_path=str(ledger_path) if ledger_path else None,
        ledger_read_only=ledger_read_only,
        mode=mode,
        margin=scaled_margin,
        guardrails=guardrails,
        task_trials=task_trials_map or None,
        pass_k=pass_k,
        multiplicity=multiplicity,
        strict_panel_disjoint=strict_panel_disjoint,
        bounds=norm_bounds,
        _scores_pre_normalized=True,
    )
    # Offline score files only carry two arms for THIS (base, cand) pair; they
    # cannot re-run hypothetical 4-arm combinations against earlier unrelated
    # PRs in the ledger. Keep the ledger's family alpha pools and verdict log,
    # without stacking or probing past revisions.
    gate.committed = []
    gate.deferred = []

    decision = gate.admit({}, mut)
    if fragment_out is not None and gate.last_fragment is not None:
        fragment_out.clear()
        fragment_out.update(gate.last_fragment)
    if intersect:
        probe_dropped = bool(probe_meta and (probe_meta["only_base"] or probe_meta["only_cand"]))
        res_dropped = bool(reserve_meta and (reserve_meta["only_base"] or reserve_meta["only_cand"]))
        if dev_meta["only_base"] or dev_meta["only_cand"] or probe_dropped or res_dropped:
            pairing: dict[str, Any] = dict(dev_meta)
            if probe_dropped:
                pairing["probe"] = probe_meta
            if res_dropped:
                pairing["reserve"] = reserve_meta
            decision.detail["pairing"] = pairing
    return decision


def _ev_meta(ev: EvalScore) -> dict[str, Any]:
    m: dict[str, Any] = {}
    if ev.cost_usd is not None:
        m["cost_usd"] = ev.cost_usd
    if ev.latency_ms is not None:
        m["latency_ms"] = ev.latency_ms
    if ev.violations:
        m["violations"] = list(ev.violations)
    return m


def _merge_ev_meta(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    out = dict(existing)
    if "cost_usd" not in out and "cost_usd" in incoming:
        out["cost_usd"] = incoming["cost_usd"]
    if "latency_ms" not in out and "latency_ms" in incoming:
        out["latency_ms"] = incoming["latency_ms"]
    if "violations" in incoming:
        merged_v = list(out.get("violations") or ())
        for v in incoming["violations"]:
            if v not in merged_v:
                merged_v.append(v)
        if merged_v:
            out["violations"] = merged_v
    return out


def _normalize_multi_metric_input(
    src: str | Path | Mapping[str, Any],
    fmt: str,
    metric_name: str,
    label: str,
    *,
    bounds: tuple[float, float] | None = None,
    junit_trials: bool = False,
    junit_time_as_latency: bool = False,
) -> dict[str, EvalScore]:
    if isinstance(src, str | Path):
        return load_eval_run(
            src,
            fmt=fmt,
            scorer=metric_name,
            bounds=bounds,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
    if isinstance(src, Mapping):
        if metric_name not in src:
            avail = ", ".join(sorted(str(k) for k in src))
            hint = f" (available: {avail})" if avail else ""
            raise InputError(f"{label}: missing metric {metric_name!r}{hint}")
        sub = src[metric_name]
        if not isinstance(sub, Mapping):
            raise InputError(
                f"{label}[{metric_name!r}]: expected a {{task_id: score}} mapping"
            )
        return _normalize_run_input(
            sub,
            fmt,
            None,
            f"{label}[{metric_name!r}]",
            bounds=bounds,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
    raise InputError(f"{label}: expected a file path or mapping, got {type(src).__name__}")


def _load_multi_metric_stage(
    base_src: str | Path | Mapping[str, Any],
    cand_src: str | Path | Mapping[str, Any],
    specs: Sequence[MetricSpec],
    fmt: str,
    tag_map: dict[str, dict[str, Any]],
    *,
    label: str,
    intersect: bool,
    junit_trials: bool = False,
    junit_time_as_latency: bool = False,
) -> tuple[
    list[Task],
    dict[str, dict[str, tuple[EvalScore, EvalScore]]],
    dict[str, int],
]:
    per_metric_tasks: dict[str, list[Task]] = {}
    per_metric_scores: dict[str, dict[str, tuple[EvalScore, EvalScore]]] = {}
    per_metric_meta: dict[str, dict[str, int]] = {}

    for sp in specs:
        b_map = _normalize_multi_metric_input(
            base_src,
            fmt,
            sp.name,
            f"{label} baseline",
            bounds=sp.bounds,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
        c_map = _normalize_multi_metric_input(
            cand_src,
            fmt,
            sp.name,
            f"{label} candidate",
            bounds=sp.bounds,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
        tlist, stable, pmeta = _pair_deck(
            b_map, c_map, tag_map, label=f"{label}:{sp.name}", intersect=intersect
        )
        per_metric_tasks[sp.name] = tlist
        per_metric_scores[sp.name] = stable
        per_metric_meta[sp.name] = pmeta

    ref_name = specs[0].name
    ref_ids = {t.id for t in per_metric_tasks[ref_name]}
    if intersect:
        shared_ids = set(ref_ids)
        for sp in specs[1:]:
            shared_ids &= {t.id for t in per_metric_tasks[sp.name]}
        if not shared_ids:
            raise InputError(f"{label}: no shared task IDs across all metrics")
        ordered_tasks = [t for t in per_metric_tasks[ref_name] if t.id in shared_ids]
        dropped_across = len(ref_ids - shared_ids)
    else:
        for sp in specs[1:]:
            cur_ids = {t.id for t in per_metric_tasks[sp.name]}
            if cur_ids != ref_ids:
                missing = sorted(ref_ids - cur_ids)
                extra = sorted(cur_ids - ref_ids)
                parts = []
                if missing:
                    shown = ", ".join(repr(x) for x in missing[:5])
                    more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
                    parts.append(f"missing {len(missing)}: {shown}{more}")
                if extra:
                    shown = ", ".join(repr(x) for x in extra[:5])
                    more = f" (+{len(extra) - 5} more)" if len(extra) > 5 else ""
                    parts.append(f"extra {len(extra)}: {shown}{more}")
                raise InputError(
                    f"{label}: metric {sp.name!r} task IDs do not match {ref_name!r}: "
                    + "; ".join(parts)
                )
        ordered_tasks = per_metric_tasks[ref_name]
        dropped_across = 0

    stage_pmeta = dict(per_metric_meta[ref_name])
    stage_pmeta["paired"] = len(ordered_tasks)
    if dropped_across:
        stage_pmeta["dropped_cross_metric"] = dropped_across
    return ordered_tasks, per_metric_scores, stage_pmeta


def _measure_multi_metric_stage(
    ordered_tasks: list[Task],
    per_metric_scores: dict[str, dict[str, tuple[EvalScore, EvalScore]]],
    specs: Sequence[MetricSpec],
    mut: Mutation,
    *,
    label: str,
    pass_k: int | None,
) -> tuple[
    dict[str, PairedResult],
    list[tuple[str, dict[str, Any], dict[str, Any]]],
]:
    in_scope = [t for t in ordered_tasks if mut.fires(t)]

    metric_results: dict[str, PairedResult] = {}
    base_meta_by_id: dict[str, dict[str, Any]] = {t.id: {} for t in in_scope}
    cand_meta_by_id: dict[str, dict[str, Any]] = {t.id: {} for t in in_scope}

    for sp in specs:
        stable = per_metric_scores[sp.name]
        has_multi_trial = False
        for t in in_scope:
            b_ev, c_ev = stable[t.id]
            b_len = len(b_ev.trials) if b_ev.trials else 1
            c_len = len(c_ev.trials) if c_ev.trials else 1
            if b_len != c_len:
                raise InputError(
                    f"{label} metric {sp.name!r}, task {t.id!r} has unequal trial counts "
                    f"({b_len} baseline vs {c_len} candidate); paired multi-trial comparison "
                    "requires equal trial counts per task"
                )
            if b_len > 1:
                has_multi_trial = True
            base_meta_by_id[t.id] = _merge_ev_meta(base_meta_by_id[t.id], _ev_meta(b_ev))
            cand_meta_by_id[t.id] = _merge_ev_meta(cand_meta_by_id[t.id], _ev_meta(c_ev))

        if has_multi_trial:
            res = eval_pair_trials(
                in_scope,
                lambda t, st=stable: (
                    st[t.id][0].trials if st[t.id][0].trials else (st[t.id][0].score,),
                    st[t.id][1].trials if st[t.id][1].trials else (st[t.id][1].score,),
                ),
                k=pass_k,
            )
        else:
            res = eval_pair(
                in_scope,
                lambda t, st=stable: (st[t.id][0].score, st[t.id][1].score),
            )
        metric_results[sp.name] = res

    meta_pairs = [(t.id, base_meta_by_id[t.id], cand_meta_by_id[t.id]) for t in in_scope]
    return metric_results, meta_pairs


def _compare_runs_multi_metric(
    base: str | Path | Mapping[str, Any],
    cand: str | Path | Mapping[str, Any],
    *,
    metrics: Sequence[MetricSpec | str],
    metric_policy: str | None,
    fmt: str,
    tasks: str | Path | Sequence[Task] | None,
    scope: str,
    probe_base: str | Path | Mapping[str, Any] | None,
    probe_cand: str | Path | Mapping[str, Any] | None,
    artifact_id: str | None,
    kind: str,
    family: str,
    guardrails: Guardrails | None,
    alpha: float,
    wealth: float | None,
    looks: int,
    min_n: int,
    ledger_path: str | Path | None,
    ledger_read_only: bool,
    fragment_out: dict[str, Any] | None,
    pass_k: int | None,
    intersect: bool,
    multiplicity: str,
    bounds: tuple[float, float] | None = None,
    strict_panel_disjoint: bool = False,
    junit_trials: bool = False,
    junit_time_as_latency: bool = False,
) -> Decision:
    parsed_specs = [parse_metric_spec(s) for s in metrics]
    if bounds is not None:
        parsed_specs = [
            MetricSpec(name=sp.name, mode=sp.mode, margin=sp.margin, bounds=sp.bounds or bounds)
            for sp in parsed_specs
        ]
    specs = tuple(parsed_specs)
    policy = resolve_metric_policy(specs, metric_policy)

    tag_map: dict[str, dict[str, Any]] = {}
    if tasks is not None:
        tlist = load_tasks(tasks) if isinstance(tasks, str | Path) else list(tasks)
        for t in tlist:
            tag_map[t.id] = dict(t.tags)

    cid = artifact_id
    if not cid:
        cid = Path(cand).stem if isinstance(cand, str | Path) else "candidate"
    mut = Mutation(
        id=cid,
        kind=kind,
        patch={"__gateadapt_compare__": True},
        scope=scope,
        family=family,
    )

    dev_tasks, dev_scores, dev_pmeta = _load_multi_metric_stage(
        base,
        cand,
        specs,
        fmt,
        tag_map,
        label="dev",
        intersect=intersect,
        junit_trials=junit_trials,
        junit_time_as_latency=junit_time_as_latency,
    )
    probe_tasks: list[Task] | None = None
    probe_scores: dict[str, dict[str, tuple[EvalScore, EvalScore]]] | None = None
    probe_pmeta: dict[str, int] | None = None
    if probe_base is not None and probe_cand is not None:
        probe_tasks, probe_scores, probe_pmeta = _load_multi_metric_stage(
            probe_base,
            probe_cand,
            specs,
            fmt,
            tag_map,
            label="probe",
            intersect=intersect,
            junit_trials=junit_trials,
            junit_time_as_latency=junit_time_as_latency,
        )
        check_disjoint({"dev": dev_tasks, "probe": probe_tasks})

    # G0 structural validation (scope features, stateful-kind global constraint, dev-ID leakage)
    # runs before scope filtering or spending any family alpha, matching Gate.admit().
    all_stage_tasks = [*dev_tasks, *(probe_tasks or [])]
    feature_spec = infer_spec(all_stage_tasks)
    g0_violations = g0_check(mut, feature_spec, {t.id for t in dev_tasks})
    if g0_violations:
        g0_detail: dict[str, Any] = {
            "mode": "multi_metric",
            "metric_policy": policy,
            "g0_violations": g0_violations,
        }
        fam_name = mut.family_name
        eff_wealth = alpha * 2.0 if wealth is None else float(wealth)
        g0_ev: dict[str, Any] = {
            "event": "verdict",
            "artifact": mut.to_dict(),
            "verdict": Verdict.REJECT.value,
            "detail": g0_detail,
            "policy": {
                "mode": "multi_metric",
                "metric_policy": policy,
                "metrics": [sp.to_dict() for sp in specs],
                "guardrails": (
                    guardrails.to_dict()
                    if guardrails is not None and guardrails.active
                    else None
                ),
            },
        }
        if ledger_read_only:
            g0_detail["provisional"] = True
            if fragment_out is not None:
                frag = build_fragment(
                    mutation_id=cid,
                    family=fam_name,
                    wealth=eff_wealth,
                    events=[g0_ev],
                )
                fragment_out.clear()
                fragment_out.update(frag)
        elif ledger_path:
            with ledger_lock(ledger_path):
                _append(ledger_path, g0_ev)
        return Decision(artifact_id=cid, verdict=Verdict.REJECT, detail=g0_detail)

    dev_n = len(dev_tasks)
    dev_results, dev_meta_pairs = _measure_multi_metric_stage(
        dev_tasks, dev_scores, specs, mut, label="dev", pass_k=pass_k
    )

    probe_results: dict[str, PairedResult] | None = None
    probe_meta_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    if probe_tasks is not None and probe_scores is not None:
        probe_results, probe_meta_pairs = _measure_multi_metric_stage(
            probe_tasks, probe_scores, specs, mut, label="probe", pass_k=pass_k
        )

    # Without G2 synthesis only the dev look runs, so AlphaPool prices at wealth/2
    # (nominal alpha), matching Gate._new_pool() when no reserve/generator is set.
    _ = looks
    extra: dict[str, Any] = {"dev_n": dev_n}
    decision = evaluate_multi_metric(
        dev_results,
        specs,
        metric_policy=policy,
        artifact_id=cid,
        kind=kind,
        scope=scope,
        family=family,
        alpha=alpha,
        wealth=wealth,
        looks=2,
        min_n=min_n,
        guardrails=guardrails,
        meta_pairs=dev_meta_pairs,
        probe_results=probe_results,
        probe_meta_pairs=probe_meta_pairs,
        multiplicity=multiplicity,
        ledger_path=ledger_path,
        ledger_read_only=ledger_read_only,
        fragment_out=fragment_out,
        extra_detail=extra,
        strict_panel_disjoint=strict_panel_disjoint,
    )
    if intersect:
        probe_dropped = bool(
            probe_pmeta
            and (
                probe_pmeta.get("only_base")
                or probe_pmeta.get("only_cand")
                or probe_pmeta.get("dropped_cross_metric")
            )
        )
        if (
            dev_pmeta.get("only_base")
            or dev_pmeta.get("only_cand")
            or dev_pmeta.get("dropped_cross_metric")
            or probe_dropped
        ):
            pairing: dict[str, Any] = dict(dev_pmeta)
            if probe_dropped:
                pairing["probe"] = probe_pmeta
            decision.detail["pairing"] = pairing
    return decision


# --------------------------------------------------- external command runner


def _parse_cmd_output(stdout: str, task_id: str) -> float | dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise AgentError(f"command produced empty stdout on task {task_id!r}")

    def _from_obj(obj: Any) -> float | dict[str, Any]:
        if isinstance(obj, Mapping):
            for key in ("score", "reward", "passed", "pass", "success"):
                if key in obj and obj[key] is not None:
                    score = _coerce_score(
                        obj[key],
                        f"command output on task {task_id!r}",
                        allow_bool_strings=True,
                        err_cls=AgentError,
                    )
                    meta = normalize_telemetry(
                        obj, f"command output on task {task_id!r}", err_cls=InputError
                    )
                    if meta:
                        return {"score": score, **meta}
                    return score
            raise AgentError(
                f"command JSON on task {task_id!r} has no 'score' or 'passed' field"
            )
        return _coerce_score(
            obj,
            f"command output on task {task_id!r}",
            allow_bool_strings=True,
            err_cls=AgentError,
        )

    parsed: Any = None
    have_json = False
    try:
        parsed = json.loads(text)
        have_json = True
    except json.JSONDecodeError:
        pass
    if have_json:
        return _from_obj(parsed)
    # Tools sometimes print logs before a final JSON/score line; try the last line.
    last = text.splitlines()[-1].strip()
    try:
        parsed = json.loads(last)
        have_json = True
    except json.JSONDecodeError:
        pass
    if have_json:
        return _from_obj(parsed)
    return _coerce_score(
        last,
        f"command output on task {task_id!r}",
        allow_bool_strings=True,
        err_cls=AgentError,
    )


def command_run(
    cmd: str | Sequence[str],
    *,
    timeout: float = 600.0,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    check_executable: bool = False,
) -> Callable[[Task, dict], float]:
    """Adapt any external executable into ``run(task, config) -> float``.

    For each episode, writes one JSON line to stdin:
        ``{"task": {"id": ..., "tags": {...}, "data": {...}}, "config": {...}}``
    and reads a score in ``[0, 1]`` from stdout as JSON (``{"score": 0.8}`` or
    ``{"passed": true}``) or a bare number. Any non-zero exit, timeout, or bad
    output raises ``AgentError`` (CLI exit 4), never masquerading as REJECT.
    """
    if isinstance(cmd, str):
        try:
            raw_argv = shlex.split(cmd, posix=(os.name != "nt"))
        except ValueError as e:
            raise InputError(f"invalid --cmd syntax: {e}") from e
        argv = [
            a[1:-1] if os.name == "nt" and len(a) >= 2 and a[0] == a[-1] and a[0] in "\"'" else a
            for a in raw_argv
        ]
    else:
        argv = [str(a) for a in cmd]
    if not argv:
        raise InputError("--cmd cannot be empty")
    if check_executable and not Path(argv[0]).is_file() and shutil.which(argv[0]) is None:
        raise InputError(f"--cmd {argv[0]!r}: executable not found")

    proc_env = None if env is None else {**os.environ, **env}
    proc_cwd = str(cwd) if cwd is not None else None

    def run(task: Task, config: dict) -> float:
        payload = json.dumps(
            {
                "task": {"id": task.id, "tags": task.tags, "data": task.data},
                "config": config,
            },
            default=str,
        ) + "\n"
        try:
            proc = subprocess.run(
                argv,
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=proc_cwd,
                env=proc_env,
            )
        except subprocess.TimeoutExpired as e:
            raise AgentError(
                f"command timed out after {timeout:g}s on task {task.id!r}"
            ) from e
        except OSError as e:
            raise AgentError(f"command failed to start on task {task.id!r}: {e}") from e
        if proc.returncode != 0:
            err = " ".join((proc.stderr or "").strip().split())
            tail = f": {err[:200]}" if err else ""
            raise AgentError(
                f"command exited {proc.returncode} on task {task.id!r}{tail}"
            )
        return _parse_cmd_output(proc.stdout, task.id)

    fp = hashlib.sha1(json.dumps(argv).encode()).hexdigest()[:10]
    prog = Path(argv[0]).name
    run.__qualname__ = f"cmd[{prog}#{fp}]"
    return run
