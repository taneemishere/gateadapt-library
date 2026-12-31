"""Multi-metric statistical gating: IUT (conjunctive) and Holm-Bonferroni (simultaneous/hybrid).

Grounds multi-metric PR gating in two distinct statistical structures:

1. **Conjunctive Intersection-Union Test (``metric_policy="iut"``)** — Berger (1982);
   Berger & Hsu (1996); FDA Multiple Endpoints Guidance (2022, Co-Primary Endpoints).
   Composite null ``H0 = union_j H0_j``. Every configured metric is tested at **full
   ``alpha_t``** with no Bonferroni penalty, valid under arbitrary dependence across
   metrics measured on the same tasks. Covers primary superiority + secondary
   non-inferiority, joint non-inferiority across all metrics, and co-primary
   superiority on all metrics.

2. **Simultaneous / Hybrid Holm-Bonferroni (``metric_policy="holm"``)** — Holm (1979);
   Logan & Tamhane (2008, *Biometrical Journal* 50(5):693–703).
   When claiming wins across ``S >= 1`` superiority metrics alongside ``G >= 0``
   non-inferiority metrics, composite null is
   ``H0 = (intersection_{s=1}^S H0_s^{sup}) U (union_{g=1}^G H0_g^{NI})``.
   All ``G`` non-inferiority metrics run at **full ``alpha_t``** (IUT), and
   Holm-Bonferroni step-down divides **only by ``S``** (never by ``S + G``),
   controlling strong FWER <= ``alpha_t`` under arbitrary metric dependence.

Harm rejection across ``K = S + G`` metrics uses Bonferroni threshold ``alpha_t / K``
so testing every metric for regression does not inflate the false-REJECT rate toward
``K * alpha_t``.

For online FDR (``multiplicity="saffron"``), a single super-uniform composite p-value
summarizes the PR:
- ``iut``:  ``p_comp = max_j p_j^{eff}``
- ``holm``: ``p_comp = max(min(1, S * p_(1)^{sup}), max_g p_g^{eff})``
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import InputError
from .guardrails import Guardrails, evaluate_guardrails, validate_telemetry_completeness
from .ledger import (
    _append,
    build_fragment,
    ledger_lock,
    policies_from_ledger,
    pools_from_ledger,
    read_ledger,
    rebuild_fdr_pool,
    validate_and_apply_fdr_steps,
)
from .models import Decision, Mutation, Verdict
from .multiplicity import AlphaPool, OnlineFDRPool
from .stats import (
    MIN_NI_MARGIN,
    PairedResult,
    inferiority_p,
    non_inferiority_feasibility,
    non_inferiority_p,
)

_VALID_POLICIES = ("iut", "holm")
_VALID_MULTIPLICITIES = ("alpha_pool", "saffron")


@dataclass(frozen=True)
class MetricSpec:
    """Declarative rule for one named metric in a multi-metric gate."""

    name: str
    mode: str = "superiority"  # "superiority" | "non_inferior"
    margin: float | None = None

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            raise InputError("metric name must be a non-empty string")
        object.__setattr__(self, "name", name)

        mode = str(self.mode).strip().lower().replace("-", "_")
        if mode not in ("superiority", "non_inferior"):
            raise InputError(
                f"metric {name!r}: mode must be 'superiority' or 'non_inferior', got {self.mode!r}"
            )
        object.__setattr__(self, "mode", mode)

        if mode == "non_inferior":
            if self.margin is None or isinstance(self.margin, bool):
                raise InputError(
                    f"metric {name!r}: non_inferior mode requires a numeric margin "
                    f"(e.g. '{name}:non-inferior:0.03')"
                )
            m = float(self.margin)
            if not math.isfinite(m) or not (MIN_NI_MARGIN <= m < 1.0):
                raise InputError(
                    f"metric {name!r}: margin must be finite in [{MIN_NI_MARGIN}, 1), got {self.margin!r}"
                )
            object.__setattr__(self, "margin", m)
        else:
            if self.margin is not None:
                raise InputError(
                    f"metric {name!r}: superiority mode does not accept a margin (got {self.margin!r})"
                )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "mode": self.mode}
        if self.margin is not None:
            d["margin"] = self.margin
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetricSpec:
        return cls(
            name=str(data["name"]),
            mode=str(data.get("mode", "superiority")),
            margin=data.get("margin"),
        )


def parse_metric_spec(raw: str | MetricSpec) -> MetricSpec:
    """Parse ``NAME``, ``NAME:superiority``, or ``NAME:non-inferior:MARGIN``."""
    if isinstance(raw, MetricSpec):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise InputError(f"metric spec must be a non-empty string, got {raw!r}")
    parts = [p.strip() for p in raw.strip().split(":")]
    if len(parts) == 1:
        return MetricSpec(name=parts[0], mode="superiority")
    if len(parts) == 2:
        name, mode = parts
        return MetricSpec(name=name, mode=mode)
    if len(parts) == 3:
        name, mode, raw_margin = parts
        try:
            margin = float(raw_margin)
        except ValueError as e:
            raise InputError(
                f"metric {name!r}: invalid margin {raw_margin!r} (expected a float)"
            ) from e
        return MetricSpec(name=name, mode=mode, margin=margin)
    raise InputError(
        f"invalid --metric spec {raw!r}: expected NAME[:superiority | :non-inferior:MARGIN]"
    )


def resolve_metric_policy(specs: Sequence[MetricSpec], metric_policy: str | None) -> str:
    """Validate specs and resolve ``metric_policy`` (failing closed when ambiguous)."""
    if not specs:
        raise InputError("at least one MetricSpec is required for multi-metric gating")
    seen: set[str] = set()
    for sp in specs:
        if sp.name in seen:
            raise InputError(f"duplicate metric name {sp.name!r}")
        seen.add(sp.name)

    n_sup = sum(1 for sp in specs if sp.mode == "superiority")
    if metric_policy is None:
        if n_sup <= 1:
            return "iut"
        raise InputError(
            f"ambiguous multi-metric policy with {n_sup} superiority metrics: "
            "specify --metric-policy iut (co-primary: ALL must win at full alpha) "
            "or --metric-policy holm (simultaneous-win: Holm-Bonferroni across superiority metrics)"
        )
    pol = str(metric_policy).strip().lower()
    if pol not in _VALID_POLICIES:
        raise InputError(
            f"metric_policy must be one of {_VALID_POLICIES}, got {metric_policy!r}"
        )
    if pol == "holm" and n_sup == 0:
        raise InputError(
            "metric_policy='holm' requires at least one superiority metric "
            "(for all non-inferiority metrics, use metric_policy='iut')"
        )
    return pol


def _validate_multiplicity(multiplicity: str) -> str:
    mult = str(multiplicity).strip().lower().replace("-", "_")
    if mult == "addis":
        raise InputError(
            "multiplicity='addis' is not supported in multi-metric gating because exact "
            "discrete sign-test p-values can violate ADDIS's conditional super-uniformity "
            "assumption (use 'saffron' or 'alpha_pool')"
        )
    if mult not in _VALID_MULTIPLICITIES:
        raise InputError(
            f"multiplicity must be one of {_VALID_MULTIPLICITIES}, got {multiplicity!r}"
        )
    return mult


def _fmt_ids(ids: Sequence[str], limit: int = 5) -> str:
    shown = ", ".join(repr(x) for x in ids[:limit])
    if len(ids) > limit:
        return f"{shown} (+{len(ids) - limit} more)"
    return shown


def _validate_metric_results(
    specs: Sequence[MetricSpec],
    metric_results: Mapping[str, PairedResult],
    *,
    stage: str = "dev",
) -> int:
    """Validate that every metric is present, covers identical task IDs, and has finite [0, 1] scores.

    Called strictly before any alpha is reserved or spent.
    """
    missing_metrics = [sp.name for sp in specs if sp.name not in metric_results]
    if missing_metrics:
        raise InputError(f"missing {stage} metric results for: {', '.join(missing_metrics)}")

    ref_name = specs[0].name
    ref_res = metric_results[ref_name]
    ref_has_rows = bool(ref_res.per_item)
    ref_ids = [row["id"] for row in ref_res.per_item] if ref_has_rows else []
    ref_id_set = set(ref_ids)
    if ref_has_rows and len(ref_id_set) != len(ref_ids):
        raise InputError(f"metric {ref_name!r} ({stage}): duplicate task IDs in per_item")

    for sp in specs:
        res = metric_results[sp.name]
        if not isinstance(res, PairedResult):
            raise InputError(f"metric {sp.name!r} ({stage}): expected PairedResult")
        if res.n != ref_res.n:
            raise InputError(
                f"metric {sp.name!r} ({stage}) has n={res.n}, expected n={ref_res.n} "
                f"(matching {ref_name!r})"
            )
        cur_has_rows = bool(res.per_item)
        if cur_has_rows != ref_has_rows and res.n > 0:
            raise InputError(
                f"metric {sp.name!r} ({stage}) per_item task IDs do not match {ref_name!r} "
                f"({'present' if cur_has_rows else 'missing'} vs {'present' if ref_has_rows else 'missing'})"
            )
        if cur_has_rows:
            ids = [row["id"] for row in res.per_item]
            id_set = set(ids)
            if len(id_set) != len(ids):
                raise InputError(f"metric {sp.name!r} ({stage}): duplicate task IDs in per_item")
            for row in res.per_item:
                cand_key = "mut" if "mut" in row else "cand"
                for side in ("base", cand_key):
                    val = row.get(side)
                    if (
                        val is None
                        or isinstance(val, bool)
                        or not math.isfinite(float(val))
                        or not (0.0 <= float(val) <= 1.0)
                    ):
                        raise InputError(
                            f"metric {sp.name!r} ({stage}), task {row.get('id')!r}: "
                            f"{side} score must be finite in [0, 1], got {val!r}"
                        )
            if id_set != ref_id_set:
                miss_in_cur = sorted(ref_id_set - id_set)
                extra_in_cur = sorted(id_set - ref_id_set)
                parts = []
                if miss_in_cur:
                    parts.append(f"missing {len(miss_in_cur)}: {_fmt_ids(miss_in_cur)}")
                if extra_in_cur:
                    parts.append(f"extra {len(extra_in_cur)}: {_fmt_ids(extra_in_cur)}")
                raise InputError(
                    f"metric {sp.name!r} ({stage}) task IDs do not match {ref_name!r}: "
                    + "; ".join(parts)
                )
    return ref_res.n


def _validate_guardrail_telemetry(
    guardrails: Guardrails | None,
    meta_pairs: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
    expected_n: int,
    expected_ids: set[str] | None,
    *,
    stage: str,
) -> None:
    """Require complete paired telemetry for every measured task when cost/latency caps apply."""
    if guardrails is None or not guardrails.active:
        return
    need_telemetry = any(
        x is not None
        for x in (
            guardrails.max_cost_usd,
            guardrails.max_cost_increase_pct,
            guardrails.max_p95_latency_ms,
            guardrails.max_latency_increase_pct,
        )
    )
    if need_telemetry and expected_n > 0:
        if len(meta_pairs) != expected_n:
            raise InputError(
                f"incomplete guardrail telemetry: expected {expected_n} {stage} meta_pairs, "
                f"got {len(meta_pairs)}"
            )
        if expected_ids is not None:
            got_ids = {tid for tid, _, _ in meta_pairs}
            if got_ids != expected_ids:
                missing = sorted(expected_ids - got_ids)
                extra = sorted(got_ids - expected_ids)
                parts = []
                if missing:
                    parts.append(f"missing {len(missing)}: {_fmt_ids(missing)}")
                if extra:
                    parts.append(f"extra {len(extra)}: {_fmt_ids(extra)}")
                raise InputError(
                    f"incomplete guardrail telemetry ({stage}): task ID mismatch: "
                    + "; ".join(parts)
                )
    validate_telemetry_completeness(guardrails, meta_pairs, stage=stage)


def _metric_policy_dict(
    specs: Sequence[MetricSpec],
    policy: str,
    guardrails: Guardrails | None,
) -> dict[str, Any]:
    return {
        "mode": "multi_metric",
        "metric_policy": policy,
        "metrics": [sp.to_dict() for sp in specs],
        "guardrails": (
            guardrails.to_dict()
            if guardrails is not None and guardrails.active
            else None
        ),
    }


def _evaluate_probe_metrics(
    specs: Sequence[MetricSpec],
    probe_results: Mapping[str, PairedResult],
    probe_meta_pairs: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
    guardrails: Guardrails | None,
    alpha: float,
    min_n: int,
) -> tuple[bool, dict[str, Any]]:
    """Veto-only transfer probe check across all metrics (Bonferroni harm threshold)."""
    k_metrics = len(specs)
    probe_harm_alpha = alpha / k_metrics
    gr_probe = (
        evaluate_guardrails(guardrails, probe_meta_pairs, stage="probe")
        if probe_meta_pairs
        else None
    )
    per_metric: dict[str, dict[str, Any]] = {}
    failed_metrics: list[str] = []
    for sp in specs:
        res = probe_results[sp.name]
        entry: dict[str, Any] = {
            "n": res.n,
            "diff": round(res.diff, 6),
            "wins": res.wins,
            "losses": res.losses,
            "mode": sp.mode,
        }
        regressed = False
        if sp.mode == "non_inferior":
            assert sp.margin is not None
            p_inf = inferiority_p(res, sp.margin)
            entry["margin"] = sp.margin
            entry["p_inferiority"] = round(p_inf, 6)
            regressed = res.n >= min_n and p_inf < (probe_harm_alpha / 2.0)
        else:
            p_two = res.p
            entry["p"] = round(p_two, 6)
            regressed = res.n >= min_n and res.diff < 0.0 and p_two < probe_harm_alpha
        entry["regressed"] = regressed
        if regressed:
            failed_metrics.append(sp.name)
        per_metric[sp.name] = entry

    probe_info: dict[str, Any] = {
        "metrics": per_metric,
        "harm_alpha": round(probe_harm_alpha, 6),
    }
    if gr_probe is not None:
        probe_info["guardrails"] = gr_probe
        if not gr_probe["passed"]:
            probe_info["breaches"] = gr_probe["breaches"]
            return False, probe_info
    if failed_metrics:
        probe_info["failed_metrics"] = failed_metrics
        return False, probe_info
    return True, probe_info


def evaluate_multi_metric(
    metric_results: Mapping[str, PairedResult],
    specs: Sequence[MetricSpec | str],
    *,
    metric_policy: str | None = None,
    artifact_id: str = "candidate",
    kind: str = "prompt_patch",
    scope: str = "all",
    family: str = "",
    alpha: float = 0.05,
    wealth: float | None = None,
    looks: int = 4,
    min_n: int = 8,
    guardrails: Guardrails | None = None,
    meta_pairs: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = (),
    probe_results: Mapping[str, PairedResult] | None = None,
    probe_meta_pairs: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = (),
    multiplicity: str = "alpha_pool",
    ledger_path: str | Path | None = None,
    ledger_read_only: bool = False,
    fragment_out: dict[str, Any] | None = None,
    extra_detail: Mapping[str, Any] | None = None,
) -> Decision:
    """Gate a candidate across multiple named metrics with IUT or Holm-Bonferroni.

    All inputs, task-ID alignment, score bounds, and guardrail telemetry are
    validated strictly before any family alpha is reserved or spent.
    """
    # --- 1. Full upfront validation (zero alpha spent if anything fails) ---
    norm_specs = tuple(parse_metric_spec(s) for s in specs)
    policy = resolve_metric_policy(norm_specs, metric_policy)
    mult = _validate_multiplicity(multiplicity)

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, int | float)
        or not math.isfinite(float(alpha))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise InputError(f"alpha must be finite in (0, 1), got {alpha!r}")
    alpha = float(alpha)
    eff_wealth = alpha * 2.0 if wealth is None else float(wealth)
    if not math.isfinite(eff_wealth) or eff_wealth <= 0.0:
        raise InputError(f"wealth must be finite > 0, got {wealth!r}")
    if isinstance(looks, bool) or not isinstance(looks, int) or looks < 1:
        raise InputError(f"looks must be an integer >= 1, got {looks!r}")
    if isinstance(min_n, bool) or not isinstance(min_n, int) or min_n < 1:
        raise InputError(f"min_n must be an integer >= 1, got {min_n!r}")

    region_n = _validate_metric_results(norm_specs, metric_results, stage="dev")
    ref_dev_rows = metric_results[norm_specs[0].name].per_item
    dev_ids = {row["id"] for row in ref_dev_rows} if ref_dev_rows else None
    _validate_guardrail_telemetry(guardrails, meta_pairs, region_n, dev_ids, stage="dev")
    if probe_results is not None:
        probe_n = _validate_metric_results(norm_specs, probe_results, stage="probe")
        ref_probe_rows = probe_results[norm_specs[0].name].per_item
        probe_ids = {row["id"] for row in ref_probe_rows} if ref_probe_rows else None
        _validate_guardrail_telemetry(
            guardrails, probe_meta_pairs, probe_n, probe_ids, stage="probe"
        )

    fam_name = family or artifact_id
    policy_record = _metric_policy_dict(norm_specs, policy, guardrails)
    art_blob = Mutation(
        id=artifact_id,
        kind=kind,
        patch={"__gateadapt_compare__": True},
        scope=scope,
        family=family,
    ).to_dict()

    # --- 2. Load pool state & check budget / target alpha ---
    pool: AlphaPool | OnlineFDRPool
    recorded_fdr_target: float | None = None
    if mult == "saffron":
        if ledger_path:
            existing_events = read_ledger(ledger_path)
            pool, recorded_fdr_target = rebuild_fdr_pool(
                existing_events, fam_name, "saffron", alpha
            )
            if recorded_fdr_target is not None and abs(recorded_fdr_target - alpha) > 1e-12:
                raise InputError(
                    f"family {fam_name!r} uses SAFFRON target_alpha={recorded_fdr_target:g} "
                    f"in ledger, cannot run at alpha={alpha:g}"
                )
        else:
            pool = OnlineFDRPool.create("saffron", alpha=alpha)
        look_alpha = pool.peek_alpha()
    else:
        pool = AlphaPool(wealth=eff_wealth, looks=looks, refund_decided=True)
        if ledger_path:
            st = pools_from_ledger(ledger_path).get(fam_name)
            if st is not None:
                pool._spent = st["spent"]
                pool._look_index = st["looks"]
        look_alpha = pool.allocate()

    # Budget exhausted before testing (omit region_n since nothing was measured)
    if look_alpha <= 0.0:
        detail: dict[str, Any] = {
            "mode": "multi_metric",
            "metric_policy": policy,
            "multiplicity": mult,
            "family": fam_name,
            "reason": "family_budget_exhausted",
        }
        if extra_detail:
            detail.update(extra_detail)
        verdict_ev_ex: dict[str, Any] = {
            "event": "verdict",
            "artifact": art_blob,
            "verdict": Verdict.ABSTAIN_WITH_RECORD.value,
            "detail": detail,
            "policy": policy_record,
        }
        if ledger_read_only:
            detail["provisional"] = True
            if fragment_out is not None:
                frag = build_fragment(
                    mutation_id=artifact_id,
                    family=fam_name,
                    wealth=eff_wealth,
                    events=[verdict_ev_ex],
                )
                fragment_out.clear()
                fragment_out.update(frag)
        elif ledger_path:
            with ledger_lock(ledger_path):
                _append(ledger_path, verdict_ev_ex)
        return Decision(artifact_id=artifact_id, verdict=Verdict.ABSTAIN_WITH_RECORD, detail=detail)

    pending_events: list[dict[str, Any]] = []
    if isinstance(pool, AlphaPool):
        pool.spend(look_alpha)
        pending_events.append({"event": "look_spend", "family": fam_name, "alpha": look_alpha})

    # --- 3. Evaluate guardrails & per-metric statistics ---
    gr = evaluate_guardrails(guardrails, meta_pairs, stage="dev") if meta_pairs else None
    k_total = len(norm_specs)
    harm_alpha = look_alpha / k_total

    sup_specs = [sp for sp in norm_specs if sp.mode == "superiority"]
    ni_specs = [sp for sp in norm_specs if sp.mode == "non_inferior"]
    n_sup = len(sup_specs)

    metric_entries: dict[str, dict[str, Any]] = {}
    sup_p_pos: dict[str, float] = {}
    raw_p_eff: dict[str, float] = {}
    raw_p_adj: dict[str, float] = {}

    for sp in norm_specs:
        res = metric_results[sp.name]
        entry: dict[str, Any] = {
            "name": sp.name,
            "mode": sp.mode,
            "n": res.n,
            "diff": round(res.diff, 6),
            "wins": res.wins,
            "losses": res.losses,
            "binary": res.binary,
            "clustered": res.clustered,
        }
        if res.trials_info is not None:
            # Copy trials_info, retaining pass_at_k / pass_power_k only when
            # all trial scores are binary (already enforced by _trial_summary,
            # double-checked here so continuous multi-trial rubrics never emit pass@k).
            tinfo = dict(res.trials_info)
            if not tinfo.get("pass_at_k"):
                tinfo.pop("pass_at_k", None)
                tinfo.pop("pass_power_k", None)
            entry["trials_info"] = tinfo

        if sp.mode == "non_inferior":
            assert sp.margin is not None
            p_ni = non_inferiority_p(res, sp.margin)
            p_inf = inferiority_p(res, sp.margin)
            ci = res.non_inferiority_ci(level=1.0 - look_alpha)
            passed = res.n >= min_n and p_ni < (look_alpha / 2.0)
            rejected = res.n >= min_n and p_inf < (harm_alpha / 2.0)
            p_eff = min(1.0, max(0.0, 2.0 * p_ni)) if res.n >= min_n else 1.0
            raw_p_eff[sp.name] = p_eff
            entry.update(
                {
                    "margin": sp.margin,
                    "p": round(p_ni, 6),
                    "p_effective": round(p_eff, 6),
                    "p_inferiority": round(p_inf, 6),
                    "ci": [round(ci[0], 6), round(ci[1], 6)],
                    "ci_level": round(1.0 - look_alpha, 6),
                    "alpha_threshold": round(look_alpha, 6),
                    "passed": passed,
                    "rejected": rejected,
                }
            )
            if not passed and res.n > 0:
                entry["ni_feasibility"] = non_inferiority_feasibility(
                    res.n,
                    sp.margin,
                    alpha=look_alpha,
                    binary=res.binary and not res.clustered,
                )
        else:
            p_two = res.p
            ci = res.ci(level=1.0 - look_alpha)
            p_pos = min(1.0, max(0.0, float(p_two))) if (res.n >= min_n and res.diff > 0.0) else 1.0
            sup_p_pos[sp.name] = p_pos
            raw_p_eff[sp.name] = p_pos
            rejected = res.n >= min_n and res.diff < 0.0 and p_two < harm_alpha
            entry.update(
                {
                    "p": round(p_two, 6),
                    "p_effective": round(p_pos, 6),
                    "ci": [round(ci[0], 6), round(ci[1], 6)],
                    "ci_level": round(1.0 - look_alpha, 6),
                    "rejected": rejected,
                }
            )
            if policy == "iut":
                entry["alpha_threshold"] = round(look_alpha, 6)
                entry["passed"] = res.n >= min_n and res.diff > 0.0 and p_two < look_alpha

        metric_entries[sp.name] = entry

    # Holm-Bonferroni step-down across the S superiority metrics ONLY (never S + G!)
    if policy == "holm":
        ordered_sup = sorted(sup_specs, key=lambda sp: (sup_p_pos[sp.name], sp.name))
        running_adj = 0.0
        step_open = True
        for rank, sp in enumerate(ordered_sup):
            mult_factor = n_sup - rank
            raw_p = sup_p_pos[sp.name]
            adj_p = min(1.0, max(running_adj, mult_factor * raw_p))
            running_adj = adj_p
            raw_p_adj[sp.name] = adj_p
            thresh = look_alpha / mult_factor
            passed = step_open and raw_p < thresh
            if not passed:
                step_open = False
            ent = metric_entries[sp.name]
            ent["p_adjusted"] = round(adj_p, 6)
            ent["holm_rank"] = rank + 1
            ent["alpha_threshold"] = round(thresh, 6)
            ent["passed"] = passed

    # --- 4. Composite super-uniform p-value & verdict ---
    ni_p_effs = [raw_p_eff[sp.name] for sp in ni_specs]
    if policy == "iut":
        all_p_effs = [raw_p_eff[sp.name] for sp in norm_specs]
        p_comp = max(all_p_effs)
        winning_metrics = [sp.name for sp in norm_specs if metric_entries[sp.name]["passed"]]
        blocking_metrics = [sp.name for sp in norm_specs if not metric_entries[sp.name]["passed"]]
        gate_passed = len(blocking_metrics) == 0
    else:
        min_holm_p = min(raw_p_adj[sp.name] for sp in sup_specs)
        p_comp = max([min_holm_p, *ni_p_effs])
        winning_metrics = [sp.name for sp in sup_specs if metric_entries[sp.name]["passed"]]
        ni_blocking = [sp.name for sp in ni_specs if not metric_entries[sp.name]["passed"]]
        sup_blocking = [] if winning_metrics else [sp.name for sp in sup_specs]
        blocking_metrics = ni_blocking + sup_blocking
        gate_passed = (len(ni_blocking) == 0) and (len(winning_metrics) > 0)

    rejected_metrics = [sp.name for sp in norm_specs if metric_entries[sp.name]["rejected"]]

    detail = {
        "mode": "multi_metric",
        "metric_policy": policy,
        "multiplicity": mult,
        "family": fam_name,
        "region_n": region_n,
        "alpha": round(look_alpha, 6),
        "harm_alpha": round(harm_alpha, 6),
        "p": round(p_comp, 6),
        "p_composite": round(p_comp, 6),
        "metrics": [metric_entries[sp.name] for sp in norm_specs],
        "winning_metrics": winning_metrics,
        "blocking_metrics": blocking_metrics,
        "rejected_metrics": rejected_metrics,
    }
    if gr is not None:
        detail["guardrails"] = gr
    if extra_detail:
        detail.update(extra_detail)

    verdict: Verdict
    p_fdr = p_comp
    if gr is not None and not gr["passed"]:
        verdict = Verdict.REJECT
        detail["caught_by"] = "guardrails"
        p_fdr = 1.0
    elif rejected_metrics:
        verdict = Verdict.REJECT
        detail["caught_by"] = "metric_harm"
        p_fdr = 1.0
    elif gate_passed:
        if probe_results is not None:
            ok_probe, probe_info = _evaluate_probe_metrics(
                norm_specs, probe_results, probe_meta_pairs, guardrails, alpha, min_n
            )
            detail["probe"] = probe_info
            if not ok_probe:
                verdict = Verdict.REJECT
                detail["caught_by"] = "transfer_probe"
                detail["transfer_probe"] = "fail"
            else:
                verdict = Verdict.COMMIT
                detail["transfer_probe"] = "pass"
        else:
            verdict = Verdict.COMMIT
            detail["transfer_probe"] = "skipped (no probe deck)"
    else:
        verdict = Verdict.ABSTAIN_WITH_RECORD
        detail["reason"] = "inconclusive"

    # --- 5. Update pool & persist to ledger / provisional fragment ---
    if isinstance(pool, AlphaPool):
        if verdict in (Verdict.COMMIT, Verdict.REJECT):
            pool.refund(look_alpha)
            pending_events.append({"event": "look_refund", "family": fam_name, "alpha": look_alpha})
    else:
        discovered = verdict == Verdict.COMMIT
        step_ev = {
            "event": "fdr_step",
            "family": fam_name,
            "algorithm": "saffron",
            "target_alpha": alpha,
            "alpha": look_alpha,
            "p": p_fdr,
            "discovered": discovered,
            "scope_corrected": False,
        }
        pool.observe(p_fdr, discovered=discovered)
        pending_events.append(step_ev)
        detail["fdr_step"] = {
            "algorithm": "saffron",
            "target_alpha": alpha,
            "alpha": round(look_alpha, 6),
            "p": round(p_fdr, 6),
            "discovered": discovered,
        }

    verdict_ev: dict[str, Any] = {
        "event": "verdict",
        "artifact": art_blob,
        "verdict": verdict.value,
        "detail": detail,
        "policy": policy_record,
    }

    if ledger_read_only:
        detail["provisional"] = True
        if fragment_out is not None:
            frag = build_fragment(
                mutation_id=artifact_id,
                family=fam_name,
                wealth=eff_wealth,
                events=[*pending_events, verdict_ev],
            )
            fragment_out.clear()
            fragment_out.update(frag)
        return Decision(artifact_id=artifact_id, verdict=verdict, detail=detail)

    if ledger_path:
        with ledger_lock(ledger_path):
            if mult == "saffron":
                existing = read_ledger(ledger_path)
                fresh_pool, fresh_target = rebuild_fdr_pool(existing, fam_name, "saffron", alpha)
                fdr_evs = [e for e in pending_events if e.get("event") == "fdr_step"]
                ok, reason_info = validate_and_apply_fdr_steps(fresh_pool, fresh_target, fdr_evs)
                if not ok:
                    if reason_info.get("reason") == "fdr_target_mismatch":
                        raise InputError(
                            f"family {fam_name!r} uses SAFFRON target_alpha="
                            f"{reason_info['expected_alpha']:g} in ledger, "
                            f"cannot commit at alpha={reason_info['fragment_alpha']:g}"
                        )
                    verdict = Verdict.ABSTAIN_WITH_RECORD
                    detail["reason"] = str(reason_info.get("reason", "fdr_level_changed"))
                    detail["fdr_revalidation"] = reason_info
                    verdict_ev["verdict"] = verdict.value
                    verdict_ev["detail"] = detail
                    _append(ledger_path, verdict_ev)
                    return Decision(artifact_id=artifact_id, verdict=verdict, detail=detail)
            else:
                st = pools_from_ledger(ledger_path).get(fam_name)
                spent_now = st["spent"] if st is not None else 0.0
                if spent_now + look_alpha > eff_wealth + 1e-12:
                    verdict = Verdict.ABSTAIN_WITH_RECORD
                    detail["reason"] = "family_budget_exhausted"
                    verdict_ev["verdict"] = verdict.value
                    verdict_ev["detail"] = detail
                    _append(ledger_path, verdict_ev)
                    return Decision(artifact_id=artifact_id, verdict=verdict, detail=detail)

            for ev in pending_events:
                _append(ledger_path, ev)
            _append(ledger_path, verdict_ev)

    return Decision(artifact_id=artifact_id, verdict=verdict, detail=detail)


def audit_multi_metric(
    ledger_path: str | Path,
    artifact_id: str,
    metric_results: Mapping[str, PairedResult],
    *,
    alpha: float = 0.05,
    min_n: int = 8,
    meta_pairs: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = (),
) -> Decision:
    """Re-audit a committed multi-metric artifact against its stored ledger policy.

    Judges the artifact by the exact metric specs, margins, and guardrails
    recorded at admission time, with Bonferroni harm alpha ``alpha / K``.
    Revokes (appending a ``revoke`` event to the ledger) if any metric shows
    confirmed harm or any stored guardrail breaches.
    """
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, int | float)
        or not math.isfinite(float(alpha))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise InputError(f"alpha must be finite in (0, 1), got {alpha!r}")
    alpha = float(alpha)
    if isinstance(min_n, bool) or not isinstance(min_n, int) or min_n < 1:
        raise InputError(f"min_n must be an integer >= 1, got {min_n!r}")

    policies = policies_from_ledger(ledger_path)
    stored = policies.get(artifact_id)
    if stored is None or stored.get("mode") != "multi_metric":
        raise InputError(
            f"artifact {artifact_id!r} has no committed multi-metric policy in {ledger_path}"
        )

    specs = tuple(MetricSpec.from_dict(m) for m in stored.get("metrics", ()))
    policy = str(stored.get("metric_policy", "iut"))
    pol_gr = Guardrails.from_dict(stored.get("guardrails"))

    n = _validate_metric_results(specs, metric_results, stage="audit")
    ref_audit_rows = metric_results[specs[0].name].per_item
    audit_ids = {row["id"] for row in ref_audit_rows} if ref_audit_rows else None
    _validate_guardrail_telemetry(pol_gr, meta_pairs, n, audit_ids, stage="audit")

    gr = evaluate_guardrails(pol_gr, meta_pairs, stage="audit") if meta_pairs else None
    k_total = len(specs)
    harm_alpha = alpha / k_total

    per_metric: list[dict[str, Any]] = []
    revoked_metrics: list[str] = []
    for sp in specs:
        res = metric_results[sp.name]
        ent: dict[str, Any] = {
            "name": sp.name,
            "mode": sp.mode,
            "n": res.n,
            "diff": round(res.diff, 6),
            "wins": res.wins,
            "losses": res.losses,
        }
        if sp.mode == "non_inferior":
            assert sp.margin is not None
            p_inf = inferiority_p(res, sp.margin)
            ci = res.non_inferiority_ci(level=1.0 - harm_alpha)
            harm = res.n >= min_n and p_inf < (harm_alpha / 2.0)
            ent.update(
                {
                    "margin": sp.margin,
                    "p_inferiority": round(p_inf, 6),
                    "ci": [round(ci[0], 6), round(ci[1], 6)],
                    "harm": harm,
                }
            )
        else:
            p_two = res.p
            harm = res.n >= min_n and res.diff < 0.0 and p_two < harm_alpha
            ent.update({"p": round(p_two, 6), "harm": harm})
        if harm:
            revoked_metrics.append(sp.name)
        per_metric.append(ent)

    gr_breach = gr is not None and not gr["passed"]
    if n < min_n and not gr_breach:
        status = "starved"
    elif gr_breach or revoked_metrics:
        status = "revoked"
    else:
        status = "kept"

    detail: dict[str, Any] = {
        "status": status,
        "mode": "multi_metric",
        "metric_policy": policy,
        "n": n,
        "harm_alpha": round(harm_alpha, 6),
        "metrics": per_metric,
        "revoked_metrics": revoked_metrics,
    }
    if gr is not None:
        detail["guardrails"] = gr

    if status == "revoked":
        reason = "guardrails" if gr_breach else "metric_harm"
        with ledger_lock(ledger_path):
            _append(
                ledger_path,
                {
                    "event": "revoke",
                    "artifact_id": artifact_id,
                    "reason": reason,
                    "detail": detail,
                },
            )
        return Decision(artifact_id=artifact_id, verdict=Verdict.REJECT, detail=detail)
    return Decision(artifact_id=artifact_id, verdict=Verdict.COMMIT, detail=detail)
