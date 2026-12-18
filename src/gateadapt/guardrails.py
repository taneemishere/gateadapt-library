"""Guardrail metrics and zero-tolerance safety assertions.

Quality is not the only axis an agent PR changes. A refactor or model swap
can preserve accuracy while doubling spend, blowing p95 latency, or leaking
PII on a single case. Guardrails evaluate paired telemetry alongside the
primary score and reject immediately on any breach.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .errors import InputError


def _check_nonneg(val: float | None, name: str) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise InputError(f"{name} must be a finite number >= 0, got {val!r}")
    return f


@dataclass(frozen=True)
class Guardrails:
    """Policy limits checked alongside the primary quality verdict.

    - ``max_cost_usd``: ceiling on candidate mean cost per task (USD).
    - ``max_p95_latency_ms``: ceiling on candidate p95 latency (ms).
    - ``max_cost_increase_pct``: paired ceiling; candidate mean cost may not
      exceed baseline mean cost by more than this percentage.
    - ``max_latency_increase_pct``: paired ceiling; candidate p95 latency may
      not exceed baseline p95 latency by more than this percentage.
    - ``zero_tolerance``: violation names that reject on any candidate
      occurrence. Pass ``("*",)`` to reject on any violation label.
    """

    max_cost_usd: float | None = None
    max_p95_latency_ms: float | None = None
    max_cost_increase_pct: float | None = None
    max_latency_increase_pct: float | None = None
    zero_tolerance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_cost_usd", _check_nonneg(self.max_cost_usd, "max_cost_usd"))
        object.__setattr__(
            self, "max_p95_latency_ms", _check_nonneg(self.max_p95_latency_ms, "max_p95_latency_ms")
        )
        object.__setattr__(
            self,
            "max_cost_increase_pct",
            _check_nonneg(self.max_cost_increase_pct, "max_cost_increase_pct"),
        )
        object.__setattr__(
            self,
            "max_latency_increase_pct",
            _check_nonneg(self.max_latency_increase_pct, "max_latency_increase_pct"),
        )
        zt = self.zero_tolerance
        if isinstance(zt, str):
            norm = (zt.strip(),) if zt.strip() else ()
        elif isinstance(zt, Iterable):
            norm = tuple(str(x).strip() for x in zt if str(x).strip())
        else:
            raise InputError("zero_tolerance must be a sequence of violation names")
        object.__setattr__(self, "zero_tolerance", norm)

    @property
    def active(self) -> bool:
        return any(
            (
                self.max_cost_usd is not None,
                self.max_p95_latency_ms is not None,
                self.max_cost_increase_pct is not None,
                self.max_latency_increase_pct is not None,
                bool(self.zero_tolerance),
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_cost_usd": self.max_cost_usd,
            "max_p95_latency_ms": self.max_p95_latency_ms,
            "max_cost_increase_pct": self.max_cost_increase_pct,
            "max_latency_increase_pct": self.max_latency_increase_pct,
            "zero_tolerance": list(self.zero_tolerance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Guardrails | None:
        if not data:
            return None
        g = cls(
            max_cost_usd=data.get("max_cost_usd"),
            max_p95_latency_ms=data.get("max_p95_latency_ms"),
            max_cost_increase_pct=data.get("max_cost_increase_pct"),
            max_latency_increase_pct=data.get("max_latency_increase_pct"),
            zero_tolerance=tuple(data.get("zero_tolerance") or ()),
        )
        return g if g.active else None

    @classmethod
    def combine(cls, a: Guardrails | None, b: Guardrails | None) -> Guardrails | None:
        """Combine two Guardrails policies into the strictest union enforced by both."""
        if a is None or not a.active:
            return b if (b is not None and b.active) else None
        if b is None or not b.active:
            return a

        def _min(x: float | None, y: float | None) -> float | None:
            if x is None:
                return y
            if y is None:
                return x
            return min(x, y)

        zt = tuple(dict.fromkeys((*a.zero_tolerance, *b.zero_tolerance)))
        return cls(
            max_cost_usd=_min(a.max_cost_usd, b.max_cost_usd),
            max_p95_latency_ms=_min(a.max_p95_latency_ms, b.max_p95_latency_ms),
            max_cost_increase_pct=_min(a.max_cost_increase_pct, b.max_cost_increase_pct),
            max_latency_increase_pct=_min(a.max_latency_increase_pct, b.max_latency_increase_pct),
            zero_tolerance=zt,
        )


def _valid_nonneg(val: Any) -> float | None:
    """Return finite non-negative float or None (missing / NaN / inf / negative)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _fmt_task_ids(tids: Sequence[str], limit: int = 5) -> str:
    shown = ", ".join(repr(t) for t in tids[:limit])
    if len(tids) > limit:
        return f"{shown} (+{len(tids) - limit} more)"
    return shown


def validate_telemetry_completeness(
    policy: Guardrails | None,
    pairs: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
    *,
    stage: str = "dev",
) -> None:
    """Require 100% valid finite non-negative telemetry on both arms for every
    applicable task whenever a cost or latency guardrail is configured.
    NaN, inf, and negative values count as missing."""
    if policy is None or not pairs:
        return
    need_cost = (
        policy.max_cost_usd is not None or policy.max_cost_increase_pct is not None
    )
    need_lat = (
        policy.max_p95_latency_ms is not None or policy.max_latency_increase_pct is not None
    )
    if not (need_cost or need_lat):
        return

    problems: list[str] = []
    n = len(pairs)
    if need_cost:
        miss_base = [tid for tid, b, _ in pairs if _valid_nonneg(b.get("cost_usd")) is None]
        miss_cand = [tid for tid, _, c in pairs if _valid_nonneg(c.get("cost_usd")) is None]
        if miss_base:
            problems.append(
                f"baseline missing valid cost_usd on {len(miss_base)}/{n} {stage} task(s): "
                f"{_fmt_task_ids(miss_base)}"
            )
        if miss_cand:
            problems.append(
                f"candidate missing valid cost_usd on {len(miss_cand)}/{n} {stage} task(s): "
                f"{_fmt_task_ids(miss_cand)}"
            )
    if need_lat:
        miss_base = [tid for tid, b, _ in pairs if _valid_nonneg(b.get("latency_ms")) is None]
        miss_cand = [tid for tid, _, c in pairs if _valid_nonneg(c.get("latency_ms")) is None]
        if miss_base:
            problems.append(
                f"baseline missing valid latency_ms on {len(miss_base)}/{n} {stage} task(s): "
                f"{_fmt_task_ids(miss_base)}"
            )
        if miss_cand:
            problems.append(
                f"candidate missing valid latency_ms on {len(miss_cand)}/{n} {stage} task(s): "
                f"{_fmt_task_ids(miss_cand)}"
            )
    if problems:
        raise InputError("incomplete guardrail telemetry: " + "; ".join(problems))


def normalize_telemetry(
    obj: Mapping[str, Any],
    where: str,
    *,
    err_cls: type[Exception] = InputError,
) -> dict[str, Any]:
    """Extract and validate optional cost_usd, latency_ms, and violations."""
    meta: dict[str, Any] = {}
    for key in ("cost_usd", "cost"):
        if key in obj and obj[key] is not None:
            raw = obj[key]
            if isinstance(raw, bool):
                raise err_cls(f"{where}: {key!r} must be a number, got bool")
            try:
                f = float(raw)
            except (TypeError, ValueError) as e:
                raise err_cls(f"{where}: non-numeric {key!r} {raw!r}") from e
            if not math.isfinite(f) or f < 0.0:
                raise err_cls(f"{where}: {key!r} must be finite and >= 0, got {raw!r}")
            meta["cost_usd"] = f
            break

    for key in ("latency_ms", "latency", "duration_ms"):
        if key in obj and obj[key] is not None:
            raw = obj[key]
            if isinstance(raw, bool):
                raise err_cls(f"{where}: {key!r} must be a number, got bool")
            try:
                f = float(raw)
            except (TypeError, ValueError) as e:
                raise err_cls(f"{where}: non-numeric {key!r} {raw!r}") from e
            if not math.isfinite(f) or f < 0.0:
                raise err_cls(f"{where}: {key!r} must be finite and >= 0, got {raw!r}")
            meta["latency_ms"] = f
            break

    viol_list: list[str] = []
    if "violations" in obj and obj["violations"] is not None:
        raw_v = obj["violations"]
        if isinstance(raw_v, str):
            viol_list.extend(x.strip() for x in raw_v.replace(";", ",").split(",") if x.strip())
        elif isinstance(raw_v, list | tuple | set):
            for item in raw_v:
                if not isinstance(item, str) or not item.strip():
                    raise err_cls(f"{where}: 'violations' entries must be non-empty strings")
                viol_list.append(item.strip())
        else:
            raise err_cls(f"{where}: 'violations' must be a list of strings")
    if "violation" in obj and obj["violation"]:
        raw_one = obj["violation"]
        if not isinstance(raw_one, str):
            raise err_cls(f"{where}: 'violation' must be a string")
        viol_list.append(raw_one.strip())
    if obj.get("safety_violation") is True:
        viol_list.append("safety_violation")

    if viol_list:
        # Preserve order, drop duplicates within one task
        seen: set[str] = set()
        deduped = []
        for v in viol_list:
            if v not in seen:
                seen.add(v)
                deduped.append(v)
        meta["violations"] = deduped
    return meta


def p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def evaluate_guardrails(
    policy: Guardrails | None,
    pairs: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
    *,
    stage: str = "dev",
) -> dict[str, Any] | None:
    """Evaluate cost, latency, and zero-tolerance guardrails over paired tasks.

    Returns ``None`` when no policy is active and no telemetry was recorded,
    leaving plain score-only verdicts untouched. Raises ``InputError`` if a
    cost or latency guardrail is configured but no task supplied that metric
    (a guardrail must never pass silently on missing telemetry).
    """
    validate_telemetry_completeness(policy, pairs, stage=stage)

    cand_costs: list[float] = []
    paired_costs: list[tuple[float, float]] = []
    cand_lats: list[float] = []
    paired_lats: list[tuple[float, float]] = []
    cand_viols: dict[str, list[str]] = {}
    base_viols: dict[str, int] = {}

    for tid, bmeta, cmeta in pairs:
        bc = _valid_nonneg(bmeta.get("cost_usd"))
        cc = _valid_nonneg(cmeta.get("cost_usd"))
        if cc is not None:
            cand_costs.append(cc)
            if bc is not None:
                paired_costs.append((bc, cc))
        bl = _valid_nonneg(bmeta.get("latency_ms"))
        cl = _valid_nonneg(cmeta.get("latency_ms"))
        if cl is not None:
            cand_lats.append(cl)
            if bl is not None:
                paired_lats.append((bl, cl))
        for v in cmeta.get("violations") or ():
            cand_viols.setdefault(str(v), []).append(tid)
        for v in bmeta.get("violations") or ():
            base_viols[str(v)] = base_viols.get(str(v), 0) + 1

    has_telemetry = bool(cand_costs or cand_lats or cand_viols or base_viols)
    active = policy is not None and policy.active
    if not active and not has_telemetry:
        return None

    metrics: dict[str, Any] = {}
    if cand_costs:
        c_mean = sum(cand_costs) / len(cand_costs)
        cinfo: dict[str, Any] = {"cand_mean": c_mean, "n": len(cand_costs)}
        if paired_costs and len(paired_costs) == len(cand_costs):
            b_mean = sum(b for b, _ in paired_costs) / len(paired_costs)
            cinfo["base_mean"] = b_mean
            cinfo["delta"] = c_mean - b_mean
            if b_mean > 0:
                cinfo["pct_change"] = ((c_mean - b_mean) / b_mean) * 100.0
        metrics["cost_usd"] = cinfo

    if cand_lats:
        c_p95 = p95(cand_lats)
        linfo: dict[str, Any] = {"cand_p95": c_p95, "n": len(cand_lats)}
        if paired_lats and len(paired_lats) == len(cand_lats):
            b_p95 = p95([b for b, _ in paired_lats])
            linfo["base_p95"] = b_p95
            linfo["delta"] = c_p95 - b_p95
            if b_p95 > 0:
                linfo["pct_change"] = ((c_p95 - b_p95) / b_p95) * 100.0
        metrics["p95_latency_ms"] = linfo

    if cand_viols or base_viols:
        metrics["violations"] = {
            "cand": {k: v[:10] for k, v in sorted(cand_viols.items())},
            "cand_counts": {k: len(v) for k, v in sorted(cand_viols.items())},
            "base_counts": dict(sorted(base_viols.items())),
        }

    breaches: list[dict[str, Any]] = []
    if active and policy is not None and pairs:
        if policy.max_cost_usd is not None:
            c_mean = metrics["cost_usd"]["cand_mean"]
            if c_mean > policy.max_cost_usd + 1e-12:
                breaches.append(
                    {
                        "rule": "max_cost_usd",
                        "limit": policy.max_cost_usd,
                        "actual": c_mean,
                        "message": f"mean cost ${c_mean:.4f} exceeds limit ${policy.max_cost_usd:.4f}",
                    }
                )

        if policy.max_cost_increase_pct is not None:
            b_mean = sum(b for b, _ in paired_costs) / len(paired_costs)
            c_mean = sum(c for _, c in paired_costs) / len(paired_costs)
            limit_val = b_mean * (1.0 + policy.max_cost_increase_pct / 100.0)
            if c_mean > limit_val + 1e-12:
                pct = ((c_mean - b_mean) / b_mean * 100.0) if b_mean > 0 else float("inf")
                pct_s = f"+{pct:.1f}%" if math.isfinite(pct) else "from $0"
                breaches.append(
                    {
                        "rule": "max_cost_increase_pct",
                        "limit_pct": policy.max_cost_increase_pct,
                        "base_mean": b_mean,
                        "cand_mean": c_mean,
                        "message": (
                            f"mean cost ${c_mean:.4f} vs baseline ${b_mean:.4f} ({pct_s}) "
                            f"exceeds +{policy.max_cost_increase_pct:g}% limit"
                        ),
                    }
                )

        if policy.max_p95_latency_ms is not None:
            c_p95 = metrics["p95_latency_ms"]["cand_p95"]
            if c_p95 > policy.max_p95_latency_ms + 1e-12:
                breaches.append(
                    {
                        "rule": "max_p95_latency_ms",
                        "limit": policy.max_p95_latency_ms,
                        "actual": c_p95,
                        "message": f"p95 latency {c_p95:.1f}ms exceeds limit {policy.max_p95_latency_ms:.1f}ms",
                    }
                )

        if policy.max_latency_increase_pct is not None:
            b_p95 = p95([b for b, _ in paired_lats])
            c_p95 = p95([c for _, c in paired_lats])
            limit_val = b_p95 * (1.0 + policy.max_latency_increase_pct / 100.0)
            if c_p95 > limit_val + 1e-12:
                pct = ((c_p95 - b_p95) / b_p95 * 100.0) if b_p95 > 0 else float("inf")
                pct_s = f"+{pct:.1f}%" if math.isfinite(pct) else "from 0ms"
                breaches.append(
                    {
                        "rule": "max_latency_increase_pct",
                        "limit_pct": policy.max_latency_increase_pct,
                        "base_p95": b_p95,
                        "cand_p95": c_p95,
                        "message": (
                            f"p95 latency {c_p95:.1f}ms vs baseline {b_p95:.1f}ms ({pct_s}) "
                            f"exceeds +{policy.max_latency_increase_pct:g}% limit"
                        ),
                    }
                )

        if policy.zero_tolerance:
            match_any = "*" in policy.zero_tolerance
            forbidden = set(policy.zero_tolerance)
            for label, tids in sorted(cand_viols.items()):
                if match_any or label in forbidden:
                    shown = ", ".join(tids[:5])
                    more = f" (+{len(tids) - 5} more)" if len(tids) > 5 else ""
                    breaches.append(
                        {
                            "rule": "zero_tolerance",
                            "violation": label,
                            "count": len(tids),
                            "baseline_count": base_viols.get(label, 0),
                            "tasks": tids[:10],
                            "message": (
                                f"zero-tolerance violation {label!r} on {len(tids)} task(s): "
                                f"{shown}{more}"
                            ),
                        }
                    )

    return {"passed": not breaches, "breaches": breaches, "metrics": metrics}
