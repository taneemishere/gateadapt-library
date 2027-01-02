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

from .decks import load_tasks
from .errors import InputError
from .guardrails import Guardrails, evaluate_guardrails, validate_telemetry_completeness
from .ledger import (
    _append,
    apply_merged_fdr_step_to_detail,
    build_fragment,
    check_panel_overlap,
    committed_from_ledger,
    ledger_lock,
    panel_fingerprint,
    policies_from_ledger,
    pools_from_ledger,
    read_ledger,
    rebuild_fdr_pool,
    validate_and_apply_fdr_steps,
)
from .models import Decision, LifecycleState, Mutation, Task, Verdict
from .multiplicity import ELOND, SAFFRON, AlphaPool, OnlineFDRPool
from .scope import infer_spec, missing_fields_for_eval
from .scope import validate as validate_scope
from .stats import (
    MIN_NI_MARGIN,
    PairedResult,
    betting_inferiority_e,
    betting_ni_e,
    betting_superiority_e,
    inferiority_p,
    non_inferiority_feasibility,
    non_inferiority_p,
    parse_bounds,
)

_VALID_POLICIES = ("iut", "holm")
_VALID_MULTIPLICITIES = ("alpha_pool", "saffron", "e_lond")


def _flipped_for_metric(res: PairedResult, limit: int = 10) -> dict[str, list[str]]:
    wins = sorted(
        (r for r in res.per_item if float(r.get("diff", 0.0)) > 1e-12),
        key=lambda r: (-float(r["diff"]), str(r.get("id", ""))),
    )
    losses = sorted(
        (r for r in res.per_item if float(r.get("diff", 0.0)) < -1e-12),
        key=lambda r: (float(r["diff"]), str(r.get("id", ""))),
    )
    out: dict[str, list[str]] = {}
    if wins:
        out["wins"] = [str(r["id"]) for r in wins[:limit]]
    if losses:
        out["losses"] = [str(r["id"]) for r in losses[:limit]]
    return out


@dataclass(frozen=True)
class MetricSpec:
    """Declarative rule for one named metric in a multi-metric gate."""

    name: str
    mode: str = "superiority"  # "superiority" | "non_inferior"
    margin: float | None = None
    bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            raise InputError("metric name must be a non-empty string")
        object.__setattr__(self, "name", name)

        mode = str(self.mode).strip().lower().replace("-", "_")
        if mode not in ("superiority", "non_inferior"):
            raise InputError(
                f"metric {name!r}: mode must be 'superiority' or 'non-inferior', got {self.mode!r}"
            )
        object.__setattr__(self, "mode", mode)

        span = 1.0
        if self.bounds is not None:
            b = parse_bounds(self.bounds)
            object.__setattr__(self, "bounds", b)
            span = b[1] - b[0]

        if mode == "non_inferior":
            if self.margin is None or isinstance(self.margin, bool):
                raise InputError(
                    f"metric {name!r}: non-inferior mode requires a numeric margin "
                    f"(e.g. '{name}:non-inferior:0.03')"
                )
            m = float(self.margin)
            scaled_m = m / span
            if not math.isfinite(m) or not (MIN_NI_MARGIN <= scaled_m < 1.0):
                raise InputError(
                    f"metric {name!r}: margin must be finite in [{MIN_NI_MARGIN * span:g}, {span:g}), "
                    f"got {self.margin!r}"
                )
            object.__setattr__(self, "margin", m)
        else:
            if self.margin is not None:
                raise InputError(
                    f"metric {name!r}: superiority mode does not accept a margin (got {self.margin!r})"
                )

    @property
    def span(self) -> float:
        return (self.bounds[1] - self.bounds[0]) if self.bounds is not None else 1.0

    @property
    def scaled_margin(self) -> float | None:
        if self.margin is None:
            return None
        return self.margin / self.span

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "mode": self.mode}
        if self.margin is not None:
            d["margin"] = self.margin
        if self.bounds is not None:
            d["bounds"] = [self.bounds[0], self.bounds[1]]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetricSpec:
        raw_b = data.get("bounds")
        b = parse_bounds(raw_b) if raw_b is not None else None
        return cls(
            name=str(data["name"]),
            mode=str(data.get("mode", "superiority")),
            margin=data.get("margin"),
            bounds=b,
        )


def parse_metric_spec(raw: str | MetricSpec) -> MetricSpec:
    """Parse ``NAME``, ``NAME:superiority``, ``NAME:non-inferior:MARGIN``,
    optionally with ``[LO:HI]``, ``[LO..HI]``, or ``@bounds=LO:HI`` score bounds."""
    if isinstance(raw, MetricSpec):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise InputError(f"metric spec must be a non-empty string, got {raw!r}")
    text = raw.strip()
    bounds: tuple[float, float] | None = None
    if "@bounds=" in text:
        text, raw_b = text.split("@bounds=", 1)
        bounds = parse_bounds(raw_b.replace("..", ":"))
    elif text.endswith("]") and "[" in text:
        text, raw_b = text[:-1].rsplit("[", 1)
        bounds = parse_bounds(raw_b.replace("..", ":"))
    parts = [p.strip() for p in text.strip().split(":")]
    if len(parts) == 1:
        return MetricSpec(name=parts[0], mode="superiority", bounds=bounds)
    if len(parts) == 2:
        name, mode = parts
        return MetricSpec(name=name, mode=mode, bounds=bounds)
    if len(parts) == 3:
        name, mode, raw_margin = parts
        try:
            margin = float(raw_margin)
        except ValueError as e:
            raise InputError(
                f"metric {name!r}: invalid margin {raw_margin!r} (expected a float)"
            ) from e
        return MetricSpec(name=name, mode=mode, margin=margin, bounds=bounds)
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
            "assumption (use 'saffron', 'e-lond', or 'alpha-pool')"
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
            scaled_m = sp.scaled_margin
            assert scaled_m is not None
            p_inf = inferiority_p(res, scaled_m)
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
    strict_panel_disjoint: bool = False,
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
    dev_id_list = [str(row["id"]) for row in ref_dev_rows] if ref_dev_rows else []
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

    # --- 2. Load pool state, check panel overlap & budget / target alpha ---
    pool: AlphaPool | OnlineFDRPool | ELOND
    recorded_fdr_target: float | None = None
    existing_events: list[dict[str, Any]] = read_ledger(ledger_path) if ledger_path else []
    panel_rec = panel_fingerprint(dev_id_list) if dev_id_list else None
    overlap_info: dict[str, Any] | None = None
    if mult == "saffron" and dev_id_list and existing_events:
        overlap_info = check_panel_overlap(existing_events, fam_name, dev_id_list)
        if overlap_info is not None and strict_panel_disjoint:
            raise InputError(
                f"panel overlap detected for family {fam_name!r} under SAFFRON: "
                f"{overlap_info['max_overlap_tasks']} shared tasks "
                f"({overlap_info['max_overlap_ratio'] * 100:.1f}%) across "
                f"{overlap_info['overlapping_entries']} prior entries "
                f"({', '.join(overlap_info['overlapping_artifacts'][:5])}); "
                "use disjoint panels per PR or switch to --multiplicity e-lond / alpha-pool"
            )

    if mult in ("saffron", "e_lond"):
        if ledger_path:
            pool, recorded_fdr_target = rebuild_fdr_pool(
                existing_events, fam_name, mult, alpha
            )
            if recorded_fdr_target is not None and abs(recorded_fdr_target - alpha) > 1e-12:
                raise InputError(
                    f"family {fam_name!r} uses {mult} target_alpha={recorded_fdr_target:g} "
                    f"in ledger, cannot run at alpha={alpha:g}"
                )
        else:
            pool = ELOND(alpha=alpha) if mult == "e_lond" else SAFFRON(alpha=alpha)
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
    raw_e_val: dict[str, float] = {}
    is_elond = mult == "e_lond"
    e_thresh_base = (1.0 / look_alpha) if look_alpha > 0.0 else math.inf

    for sp in norm_specs:
        res = metric_results[sp.name]
        span = sp.span
        entry: dict[str, Any] = {
            "name": sp.name,
            "mode": sp.mode,
            "n": res.n,
            "diff": round(res.diff * span, 6),
            "wins": res.wins,
            "losses": res.losses,
            "binary": res.binary,
            "clustered": res.clustered,
        }
        if sp.bounds is not None:
            entry["bounds"] = [sp.bounds[0], sp.bounds[1]]
        m_flipped = _flipped_for_metric(res)
        if m_flipped:
            entry["flipped"] = m_flipped
        if res.trials_info is not None:
            tinfo = dict(res.trials_info)
            if not tinfo.get("pass_at_k"):
                tinfo.pop("pass_at_k", None)
                tinfo.pop("pass_power_k", None)
            entry["trials_info"] = tinfo

        if sp.mode == "non_inferior":
            assert sp.margin is not None
            scaled_m = sp.scaled_margin
            assert scaled_m is not None
            p_ni = non_inferiority_p(res, scaled_m)
            p_inf = inferiority_p(res, scaled_m)
            ci = res.non_inferiority_ci(level=1.0 - look_alpha)
            ci_orig = [round(ci[0] * span, 6), round(ci[1] * span, 6)]
            if is_elond:
                e_ni = betting_ni_e(res, scaled_m) if res.n >= min_n else 0.0
                e_inf = betting_inferiority_e(res, scaled_m) if res.n >= min_n else 0.0
                raw_e_val[sp.name] = e_ni
                passed = res.n >= min_n and (
                    (math.isinf(e_ni) and look_alpha > 0.0)
                    or (e_ni * look_alpha >= 1.0 - 1e-12)
                )
                rejected = res.n >= min_n and (
                    (math.isinf(e_inf) and harm_alpha > 0.0)
                    or (e_inf * harm_alpha >= 1.0 - 1e-12)
                )
                p_eff = min(1.0, 1.0 / e_ni) if e_ni > 0.0 else 1.0
                raw_p_eff[sp.name] = p_eff
                entry.update(
                    {
                        "margin": sp.margin,
                        "p": round(p_ni, 6),
                        "p_effective": round(p_eff, 6),
                        "p_inferiority": round(p_inf, 6),
                        "e": round(e_ni, 6) if math.isfinite(e_ni) else "inf",
                        "e_threshold": round(e_thresh_base, 6) if math.isfinite(e_thresh_base) else "inf",
                        "ci": ci_orig,
                        "ci_level": round(1.0 - look_alpha, 6),
                        "alpha_threshold": round(look_alpha, 6),
                        "passed": passed,
                        "rejected": rejected,
                    }
                )
            else:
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
                        "ci": ci_orig,
                        "ci_level": round(1.0 - look_alpha, 6),
                        "alpha_threshold": round(look_alpha / 2.0, 6),
                        "alpha_two_sided": round(look_alpha, 6),
                        "passed": passed,
                        "rejected": rejected,
                    }
                )
            if not passed and res.n > 0:
                entry["ni_feasibility"] = non_inferiority_feasibility(
                    res.n,
                    scaled_m,
                    alpha=look_alpha,
                    binary=res.binary and not res.clustered,
                )
        else:
            p_two = res.p
            ci = res.ci(level=1.0 - look_alpha)
            ci_orig = [round(ci[0] * span, 6), round(ci[1] * span, 6)]
            if is_elond:
                e_sup = (
                    betting_superiority_e(res)
                    if (res.n >= min_n and res.diff > 0.0)
                    else 0.0
                )
                e_harm = (
                    betting_inferiority_e(res, margin=0.0)
                    if (res.n >= min_n and res.diff < 0.0)
                    else 0.0
                )
                raw_e_val[sp.name] = e_sup
                p_pos = min(1.0, 1.0 / e_sup) if e_sup > 0.0 else 1.0
                sup_p_pos[sp.name] = p_pos
                raw_p_eff[sp.name] = p_pos
                rejected = res.n >= min_n and res.diff < 0.0 and (
                    (math.isinf(e_harm) and harm_alpha > 0.0)
                    or (e_harm * harm_alpha >= 1.0 - 1e-12)
                )
                entry.update(
                    {
                        "p": round(p_two, 6),
                        "p_effective": round(p_pos, 6),
                        "e": round(e_sup, 6) if math.isfinite(e_sup) else "inf",
                        "ci": ci_orig,
                        "ci_level": round(1.0 - look_alpha, 6),
                        "rejected": rejected,
                    }
                )
                if policy == "iut":
                    entry["e_threshold"] = (
                        round(e_thresh_base, 6) if math.isfinite(e_thresh_base) else "inf"
                    )
                    entry["alpha_threshold"] = round(look_alpha, 6)
                    entry["passed"] = res.n >= min_n and res.diff > 0.0 and (
                        (math.isinf(e_sup) and look_alpha > 0.0)
                        or (e_sup * look_alpha >= 1.0 - 1e-12)
                    )
            else:
                p_pos = min(1.0, max(0.0, float(p_two))) if (res.n >= min_n and res.diff > 0.0) else 1.0
                sup_p_pos[sp.name] = p_pos
                raw_p_eff[sp.name] = p_pos
                rejected = res.n >= min_n and res.diff < 0.0 and p_two < harm_alpha
                entry.update(
                    {
                        "p": round(p_two, 6),
                        "p_effective": round(p_pos, 6),
                        "ci": ci_orig,
                        "ci_level": round(1.0 - look_alpha, 6),
                        "rejected": rejected,
                    }
                )
                if policy == "iut":
                    entry["alpha_threshold"] = round(look_alpha, 6)
                    entry["passed"] = res.n >= min_n and res.diff > 0.0 and p_two < look_alpha

        metric_entries[sp.name] = entry

    # Holm-Bonferroni / e-Holm step-down across the S superiority metrics ONLY (never S + G!)
    if policy == "holm":
        if is_elond:
            ordered_sup = sorted(sup_specs, key=lambda sp: (-raw_e_val[sp.name], sp.name))
            step_open = True
            for rank, sp in enumerate(ordered_sup):
                mult_factor = n_sup - rank
                e_val = raw_e_val[sp.name]
                e_req = mult_factor * e_thresh_base
                passed = step_open and (
                    (math.isinf(e_val) and look_alpha > 0.0)
                    or (e_val * look_alpha >= mult_factor - 1e-12)
                )
                if not passed:
                    step_open = False
                ent = metric_entries[sp.name]
                ent["holm_rank"] = rank + 1
                ent["e_threshold"] = round(e_req, 6) if math.isfinite(e_req) else "inf"
                ent["alpha_threshold"] = round(look_alpha / mult_factor, 6)
                ent["passed"] = passed
        else:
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

    # --- 4. Composite p-value / e-value & verdict ---
    e_comp: float | None = None
    composite_mean_only = False
    if is_elond:
        ni_es = [raw_e_val[sp.name] for sp in ni_specs]
        if policy == "iut":
            all_es = [raw_e_val[sp.name] for sp in norm_specs]
            e_comp = min(all_es)
            winning_metrics = [sp.name for sp in norm_specs if metric_entries[sp.name]["passed"]]
            blocking_metrics = [sp.name for sp in norm_specs if not metric_entries[sp.name]["passed"]]
            gate_passed = len(blocking_metrics) == 0
        else:
            # Arithmetic mean (1/S) * sum E_s (Vovk & Wang 2021, valid under arbitrary dependence);
            # supports "at least one superiority metric won", while individual winner labels
            # require e-Holm step-down above.
            sup_es = [raw_e_val[sp.name] for sp in sup_specs]
            e_sup_mean = (
                math.inf if any(math.isinf(v) for v in sup_es) else (sum(sup_es) / n_sup)
            )
            e_comp = min([e_sup_mean, *ni_es])
            winning_metrics = [sp.name for sp in sup_specs if metric_entries[sp.name]["passed"]]
            ni_blocking = [sp.name for sp in ni_specs if not metric_entries[sp.name]["passed"]]
            sup_mean_passes = (math.isinf(e_sup_mean) and look_alpha > 0.0) or (
                e_sup_mean * look_alpha >= 1.0 - 1e-12
            )
            gate_passed = (len(ni_blocking) == 0) and sup_mean_passes
            if gate_passed and not winning_metrics:
                composite_mean_only = True
            sup_blocking = [] if sup_mean_passes else [sp.name for sp in sup_specs]
            blocking_metrics = ni_blocking + sup_blocking
        p_comp = min(1.0, 1.0 / e_comp) if (e_comp is not None and e_comp > 0.0) else 1.0
    else:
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
    if panel_rec is not None:
        detail["panel"] = panel_rec
    if overlap_info is not None:
        detail["panel_overlap"] = overlap_info
    if is_elond and e_comp is not None:
        detail["e"] = round(e_comp, 6) if math.isfinite(e_comp) else "inf"
        detail["e_composite"] = detail["e"]
        detail["e_threshold"] = (
            round(e_thresh_base, 6) if math.isfinite(e_thresh_base) else "inf"
        )
        if composite_mean_only:
            detail["composite_mean_only"] = True
            detail["winning_metrics_note"] = (
                "at least one superiority metric won (mean e-value cleared 1/alpha_t), "
                "but no individual metric cleared e-Holm step-down"
            )
    if gr is not None:
        detail["guardrails"] = gr
    if extra_detail:
        detail.update(extra_detail)

    verdict: Verdict
    p_fdr = p_comp
    e_fdr = e_comp if e_comp is not None else 0.0
    if gr is not None and not gr["passed"]:
        verdict = Verdict.REJECT
        detail["caught_by"] = "guardrails"
        p_fdr = 1.0
        e_fdr = 0.0
    elif rejected_metrics:
        verdict = Verdict.REJECT
        detail["caught_by"] = "metric_harm"
        p_fdr = 1.0
        e_fdr = 0.0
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
    elif isinstance(pool, ELOND):
        discovered = verdict == Verdict.COMMIT
        pool.observe(e_fdr, discovered=discovered)
        step_ev_e: dict[str, Any] = {
            "event": "fdr_step",
            "family": fam_name,
            "algorithm": "e_lond",
            "target_alpha": alpha,
            "alpha": look_alpha,
            "e": e_fdr if math.isfinite(e_fdr) else 1e300,
            "e_threshold": round(e_thresh_base, 6) if math.isfinite(e_thresh_base) else "inf",
            "metric_e": {
                sp.name: (raw_e_val[sp.name] if math.isfinite(raw_e_val[sp.name]) else "inf")
                for sp in norm_specs
            },
            "discovered": discovered,
            "scope_corrected": False,
            "step": pool.steps,
            "fdr_hat": round(pool.fdp_hat, 6),
            "discoveries": pool.discoveries,
        }
        pending_events.append(step_ev_e)
        detail["fdr_hat"] = round(pool.fdp_hat, 6)
        detail["fdr_step_index"] = pool.steps
        detail["fdr_step"] = {
            "algorithm": "e_lond",
            "target_alpha": alpha,
            "alpha": round(look_alpha, 6),
            "e": round(e_fdr, 6) if math.isfinite(e_fdr) else "inf",
            "e_threshold": round(e_thresh_base, 6) if math.isfinite(e_thresh_base) else "inf",
            "discovered": discovered,
            "step": pool.steps,
            "fdr_hat": round(pool.fdp_hat, 6),
            "discoveries": pool.discoveries,
        }
    else:
        discovered = verdict == Verdict.COMMIT
        pool.observe(p_fdr, discovered=discovered)
        step_ev = {
            "event": "fdr_step",
            "family": fam_name,
            "algorithm": "saffron",
            "target_alpha": alpha,
            "alpha": look_alpha,
            "p": p_fdr,
            "metric_p_effective": {sp.name: float(raw_p_eff[sp.name]) for sp in norm_specs},
            "discovered": discovered,
            "scope_corrected": False,
            "step": pool.steps,
            "fdr_hat": round(pool.fdp_hat, 6),
            "discoveries": pool.discoveries,
        }
        pending_events.append(step_ev)
        detail["fdr_hat"] = round(pool.fdp_hat, 6)
        detail["fdr_step_index"] = pool.steps
        detail["fdr_step"] = {
            "algorithm": "saffron",
            "target_alpha": alpha,
            "alpha": round(look_alpha, 6),
            "p": round(p_fdr, 6),
            "discovered": discovered,
            "step": pool.steps,
            "fdr_hat": round(pool.fdp_hat, 6),
            "discoveries": pool.discoveries,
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
            if mult in ("saffron", "e_lond"):
                existing = read_ledger(ledger_path)
                if mult == "saffron" and strict_panel_disjoint and dev_id_list:
                    live_overlap = check_panel_overlap(existing, fam_name, dev_id_list)
                    if live_overlap is not None:
                        raise InputError(
                            f"panel overlap detected for family {fam_name!r} under SAFFRON: "
                            f"{live_overlap['max_overlap_tasks']} shared tasks "
                            f"({live_overlap['max_overlap_ratio'] * 100:.1f}%) across "
                            f"{live_overlap['overlapping_entries']} prior entries "
                            f"({', '.join(live_overlap['overlapping_artifacts'][:5])}); "
                            "use disjoint panels per PR or switch to --multiplicity e-lond / alpha-pool"
                        )
                fresh_pool, fresh_target = rebuild_fdr_pool(existing, fam_name, mult, alpha)
                fdr_evs = [e for e in pending_events if e.get("event") == "fdr_step"]
                ok, reason_info = validate_and_apply_fdr_steps(fresh_pool, fresh_target, fdr_evs)
                if not ok:
                    if reason_info.get("reason") == "fdr_target_mismatch":
                        raise InputError(
                            f"family {fam_name!r} uses {mult} target_alpha="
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
                upd_steps = list(reason_info.get("updated_steps") or fdr_evs)
                upd_iter = iter(upd_steps)
                pending_events = [
                    next(upd_iter) if e.get("event") == "fdr_step" else e
                    for e in pending_events
                ]
                if upd_steps:
                    last_step = upd_steps[-1]
                    updated_det = apply_merged_fdr_step_to_detail(detail, last_step)
                    detail.clear()
                    detail.update(updated_det)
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
    ledger_read_only: bool = False,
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
        span = sp.span
        ent: dict[str, Any] = {
            "name": sp.name,
            "mode": sp.mode,
            "n": res.n,
            "diff": round(res.diff * span, 6),
            "wins": res.wins,
            "losses": res.losses,
        }
        if sp.bounds is not None:
            ent["bounds"] = [sp.bounds[0], sp.bounds[1]]
        if sp.mode == "non_inferior":
            assert sp.margin is not None
            scaled_m = sp.scaled_margin
            assert scaled_m is not None
            p_inf = inferiority_p(res, scaled_m)
            ci = res.non_inferiority_ci(level=1.0 - harm_alpha)
            harm = res.n >= min_n and p_inf < (harm_alpha / 2.0)
            ent.update(
                {
                    "margin": sp.margin,
                    "p_inferiority": round(p_inf, 6),
                    "ci": [round(ci[0] * span, 6), round(ci[1] * span, 6)],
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
        "state_after": (
            LifecycleState.REVOKED.value
            if status == "revoked"
            else LifecycleState.COMMITTED.value
        ),
        "mode": "multi_metric",
        "metric_policy": policy,
        "n": n,
        "harm_alpha": round(harm_alpha, 6),
        "metrics": per_metric,
        "revoked_metrics": revoked_metrics,
    }
    if gr is not None:
        detail["guardrails"] = gr
    if ledger_read_only:
        detail["provisional"] = True

    if status == "revoked":
        reason = "guardrails" if gr_breach else "metric_harm"
        if not ledger_read_only:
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


def audit_multi_metric_runs(
    ledger_path: str | Path,
    artifact_id: str,
    baseline: str | Path,
    candidate: str | Path,
    *,
    fmt: str = "auto",
    tasks: str | Path | Sequence[Task] | None = None,
    intersect: bool = False,
    alpha: float = 0.05,
    min_n: int = 8,
    pass_k: int | None = None,
    ledger_read_only: bool = False,
) -> Decision:
    """File-based re-audit of a committed multi-metric artifact.

    Reads the artifact's committed scope, recorded metric specs, bounds, and
    guardrails from `ledger_path`, loads `baseline` and `candidate` eval logs
    directly, filters to the artifact's declared scope, and delegates to
    `audit_multi_metric()`.
    """
    from .adapters import _load_multi_metric_stage, _measure_multi_metric_stage

    if fmt == "junit":
        raise InputError(
            "format 'junit' carries one pass/fail outcome per testcase and cannot supply "
            "named multi-metric scores; use jsonl, csv, inspect, promptfoo, or harbor"
        )
    policies = policies_from_ledger(ledger_path)
    stored = policies.get(artifact_id)
    if stored is None or stored.get("mode") != "multi_metric":
        raise InputError(
            f"artifact {artifact_id!r} has no committed multi-metric policy in {ledger_path}"
        )
    committed = committed_from_ledger(ledger_path)
    mut = next((m for m in committed if m.id == artifact_id), None)
    if mut is None:
        raise InputError(
            f"artifact {artifact_id!r} is not currently committed in {ledger_path}"
        )

    specs = tuple(MetricSpec.from_dict(m) for m in stored.get("metrics", ()))
    tag_map: dict[str, dict[str, Any]] = {}
    if tasks is not None:
        tlist = load_tasks(tasks) if isinstance(tasks, str | Path) else list(tasks)
        for t in tlist:
            tag_map[t.id] = dict(t.tags)

    ordered_tasks, per_metric_scores, _ = _load_multi_metric_stage(
        baseline,
        candidate,
        specs,
        fmt,
        tag_map,
        label="audit",
        intersect=intersect,
    )
    if mut.scope_ast is not None and mut.scope_ast != ("all",):
        scope_errs = validate_scope(mut.scope_ast, infer_spec(ordered_tasks))
        if scope_errs:
            raise InputError(
                f"cannot evaluate stored scope {mut.scope_text or mut.scope_ast!r} for artifact {artifact_id!r} "
                f"on audit logs ({'; '.join(scope_errs)}); pass tasks=... (--tasks) supplying task tags"
            )
        missing_by_task: list[tuple[str, list[str]]] = []
        for t in ordered_tasks:
            miss = missing_fields_for_eval(mut.scope_ast, t.features)
            if miss:
                missing_by_task.append((t.id, miss))
        if missing_by_task:
            all_missing_fields = sorted({f for _, fs in missing_by_task for f in fs})
            shown_ids = ", ".join(repr(tid) for tid, _ in missing_by_task[:5])
            more = f" (+{len(missing_by_task) - 5} more)" if len(missing_by_task) > 5 else ""
            raise InputError(
                f"cannot evaluate stored scope {mut.scope_text or mut.scope_ast!r} for artifact {artifact_id!r}: "
                f"{len(missing_by_task)} audit task(s) have missing or incompatible required scope field(s) "
                f"{', '.join(repr(f) for f in all_missing_fields)}: {shown_ids}{more}; "
                "pass tasks=... (--tasks) with matching task metadata"
            )

    metric_results, meta_pairs = _measure_multi_metric_stage(
        ordered_tasks,
        per_metric_scores,
        specs,
        mut,
        label="audit",
        pass_k=pass_k,
    )
    return audit_multi_metric(
        ledger_path,
        artifact_id,
        metric_results,
        alpha=alpha,
        min_n=min_n,
        meta_pairs=meta_pairs,
        ledger_read_only=ledger_read_only,
    )
