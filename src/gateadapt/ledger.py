"""ledger.jsonl: one append-only line per gate event, verdicts, re-audits,
revocations. The ledger is the public record: every committed artifact
carries its evidence, and a revoked artifact stays visible (revocation is
an event, not a deletion).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .errors import InputError
from .models import Mutation


@contextmanager
def ledger_lock(path: str | Path) -> Iterator[None]:
    """Exclusive cross-process lock on a ledger (a sidecar `.lock` file).

    Holding it across read-then-append makes the pair a transaction, which
    is what keeps two concurrent admits from both spending the last share
    of a family's alpha budget. Not reentrant: inside the lock, write with
    `_append`, not `append_event`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p.with_name(p.name + ".lock"), "a+b") as fh:
        try:
            import fcntl
        except ImportError:  # Windows
            import msvcrt

            fh.seek(0)
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    continue  # LK_LOCK gives up after ~10s; keep waiting
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _append(path: str | Path, event: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    event = {"ts": round(time.time(), 3), **event}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=False) + "\n")


def append_event(path: str | Path, event: dict[str, Any]) -> None:
    with ledger_lock(path):
        _append(path, event)


def read_ledger(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    events = []
    for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except ValueError as e:
            # the ledger is the record; never guess past a damaged line
            raise InputError(f"ledger {p}:{ln} is not valid JSON ({e})") from e
    return events


def committed_from_ledger(path: str | Path) -> list[Mutation]:
    """Rebuild the live committed set: COMMIT/SCOPE_CORRECT artifacts that
    were never revoked. Only serializable artifacts rebuild, callable
    scopes/apply can't round-trip a file."""
    committed: dict[str, Mutation] = {}
    order: list[str] = []
    for ev in read_ledger(path):
        kind = ev.get("event")
        if kind == "verdict":
            verdict = ev.get("verdict")
            art = ev.get("artifact") or {}
            if verdict in ("commit", "scope_correct") and art.get("serializable", True):
                m = Mutation.from_dict(art)
                if verdict == "scope_correct":
                    narrowed = (ev.get("detail") or {}).get("narrowed_scope")
                    if narrowed:
                        from .scope import from_jsonable

                        m = m.with_scope(from_jsonable(narrowed))
                if m.id not in committed:
                    order.append(m.id)
                committed[m.id] = m
            # a reject verdict never un-commits: it judged a candidate, not the
            # committed set. Only an explicit revoke event removes an artifact
        elif kind == "revoke":
            committed.pop(ev.get("artifact_id", ""), None)
    return [committed[i] for i in order if i in committed]


def pools_from_ledger(path: str | Path) -> dict[str, dict[str, Any]]:
    """Rebuild per-family pool state (spent wealth, look count) from the
    ledger's look_spend/look_refund events, so multiplicity control carries
    across processes and CI runs, the same way the committed set does."""
    pools: dict[str, dict[str, Any]] = {}
    for ev in read_ledger(path):
        kind = ev.get("event")
        if kind not in ("look_spend", "look_refund"):
            continue
        st = pools.setdefault(ev["family"], {"spent": 0.0, "looks": 0})
        if kind == "look_spend":
            st["spent"] += float(ev["alpha"])
            st["looks"] += 1
        else:
            st["spent"] = max(0.0, st["spent"] - float(ev["alpha"]))
    return pools


def fdr_steps_from_ledger(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Rebuild per-family online FDR step history (`fdr_step` events) from the
    ledger so SAFFRON state carries across processes and CI runs."""
    steps: dict[str, list[dict[str, Any]]] = {}
    for ev in read_ledger(path):
        if ev.get("event") != "fdr_step":
            continue
        fam = str(ev.get("family", ""))
        if not fam:
            continue
        steps.setdefault(fam, []).append(
            {
                "algorithm": str(ev.get("algorithm", "saffron")),
                "alpha": float(ev.get("alpha", 0.0)),
                "p": float(ev.get("p", 1.0)),
                "discovered": bool(ev.get("discovered", False)),
                "target_alpha": float(ev.get("target_alpha", 0.05)),
                "scope_corrected": bool(ev.get("scope_corrected", False)),
            }
        )
    return steps


_PANEL_MAX_IDS = 5000


def panel_fingerprint(task_ids: Sequence[str]) -> dict[str, Any]:
    """Canonical panel fingerprint for task-ID overlap tracking across PRs."""
    sorted_ids = sorted({str(t) for t in task_ids if str(t)})
    digest = hashlib.sha256("\n".join(sorted_ids).encode("utf-8")).hexdigest()[:16]
    fp: dict[str, Any] = {
        "panel_hash": digest,
        "panel_n": len(sorted_ids),
    }
    if len(sorted_ids) <= _PANEL_MAX_IDS:
        fp["task_ids"] = sorted_ids
    else:
        fp["task_ids"] = sorted_ids[:_PANEL_MAX_IDS]
        fp["task_ids_truncated"] = True
    return fp


def _extract_panel_from_event(ev: dict[str, Any]) -> dict[str, Any] | None:
    if ev.get("event") != "verdict":
        return None
    det = ev.get("detail")
    if isinstance(det, dict) and isinstance(det.get("panel"), dict):
        return det["panel"]
    if isinstance(ev.get("panel"), dict):
        return ev["panel"]
    return None


def family_panels_from_events(
    events: Sequence[dict[str, Any]],
    family: str,
) -> list[dict[str, Any]]:
    """Return panel records for every earlier verdict in `family`."""
    out: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("event") != "verdict":
            continue
        det = ev.get("detail") if isinstance(ev.get("detail"), dict) else {}
        art = ev.get("artifact") if isinstance(ev.get("artifact"), dict) else {}
        ev_fam = str(det.get("family") or art.get("family") or "")
        if ev_fam != family:
            continue
        panel = _extract_panel_from_event(ev)
        if panel is None:
            continue
        raw_ids = panel.get("task_ids")
        ids_set = {str(t) for t in raw_ids} if isinstance(raw_ids, list) else set()
        out.append({
            "artifact_id": str(art.get("id") or ev.get("artifact_id") or "?"),
            "panel_hash": str(panel.get("panel_hash") or ""),
            "panel_n": int(panel.get("panel_n") or len(ids_set)),
            "task_ids": ids_set,
        })
    return out


def check_panel_overlap(
    events: Sequence[dict[str, Any]],
    family: str,
    task_ids: Sequence[str],
) -> dict[str, Any] | None:
    """Check `task_ids` against **every** earlier verdict in `family`.

    Returns `None` when the panel is disjoint from every prior entry in
    `family`, or a structured overlap summary listing the worst overlap and
    all overlapping earlier artifacts.
    """
    incoming = {str(t) for t in task_ids if str(t)}
    if not incoming:
        return None
    prior = family_panels_from_events(events, family)
    if not prior:
        return None
    in_hash = panel_fingerprint(sorted(incoming))["panel_hash"]
    hits: list[dict[str, Any]] = []
    for entry in prior:
        prev_ids: set[str] = entry["task_ids"]
        if prev_ids:
            shared = len(incoming & prev_ids)
            exact = (shared == len(incoming) == len(prev_ids)) or (
                bool(entry["panel_hash"]) and entry["panel_hash"] == in_hash
            )
        elif entry["panel_hash"] and entry["panel_hash"] == in_hash:
            shared = len(incoming)
            exact = True
        else:
            shared = 0
            exact = False
        if shared > 0:
            hits.append({
                "artifact_id": entry["artifact_id"],
                "shared": shared,
                "ratio": shared / len(incoming),
                "exact": exact,
            })
    if not hits:
        return None
    worst = max(hits, key=lambda h: (h["shared"], h["ratio"]))
    return {
        "overlapping_entries": len(hits),
        "total_prior_entries": len(prior),
        "max_overlap_tasks": worst["shared"],
        "max_overlap_ratio": round(worst["ratio"], 4),
        "exact_reuse": any(h["exact"] for h in hits),
        "overlapping_artifacts": [h["artifact_id"] for h in hits[:10]],
    }


def _new_fdr_pool(algorithm: str, target_alpha: float) -> Any:
    from .multiplicity import ADDIS, ELOND, SAFFRON

    if algorithm == "e_lond":
        return ELOND(alpha=target_alpha)
    if algorithm == "addis":
        return ADDIS(alpha=target_alpha)
    return SAFFRON(alpha=target_alpha)


def _observe_fdr_event(pool: Any, ev: dict[str, Any]) -> tuple[float, bool]:
    algo = str(ev.get("algorithm", getattr(pool, "algorithm", "saffron")))
    disc = bool(ev.get("discovered", False))
    if algo == "e_lond":
        return pool.observe(float(ev.get("e", 0.0)), discovered=disc)
    return pool.observe(float(ev.get("p", 1.0)), discovered=disc)


def rebuild_fdr_pool(
    events: Sequence[dict[str, Any]],
    family: str,
    algorithm: str,
    target_alpha: float,
) -> tuple[Any, float | None]:
    """Authoritative online-FDR pool reconstruction shared by Gate and
    `merge_fragments`.

    Returns `(pool, recorded_target_alpha)` where `recorded_target_alpha` is
    `None` if the family has no prior `fdr_step` events for `algorithm`.
    Raises `InputError` if recorded history for `(family, algorithm)` used a
    different `target_alpha` (changing `--alpha` mid-stream would rewrite
    past discovery thresholds).
    """
    fam_steps = [
        ev
        for ev in events
        if ev.get("event") == "fdr_step"
        and str(ev.get("family", "")) == family
        and str(ev.get("algorithm", "saffron")) == algorithm
    ]
    recorded_target: float | None = None
    if fam_steps:
        recorded_target = float(fam_steps[0].get("target_alpha", target_alpha))
        if abs(recorded_target - float(target_alpha)) > 1e-12:
            raise InputError(
                f"family {family!r} ({algorithm}) already recorded at target alpha "
                f"{recorded_target:g}; cannot switch to {float(target_alpha):g} "
                "(keep --alpha fixed for this family or start a new --family)"
            )
    eff_target = recorded_target if recorded_target is not None else float(target_alpha)
    pool = _new_fdr_pool(algorithm, eff_target)
    for ev in fam_steps:
        ev_target = float(ev.get("target_alpha", eff_target))
        if abs(ev_target - eff_target) > 1e-12:
            raise InputError(
                f"ledger has inconsistent target_alpha values for family {family!r} "
                f"({eff_target:g} vs {ev_target:g})"
            )
        _observe_fdr_event(pool, ev)
    return pool, recorded_target


def validate_and_apply_fdr_steps(
    pool: Any,
    recorded_target: float | None,
    fdr_events: Sequence[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """Replay pending `fdr_step` events against `pool` atomically.

    Shared by both writable-ledger publication (`Gate._record`) and cross-PR
    `merge_fragments`. Re-decides every `discovered=True` step against the
    authoritative merge-order `alpha_now` and returns updated step records
    carrying the true merge-order `alpha`, `step`, `fdr_hat`, and `discoveries`
    so `ledger.jsonl` never persists stale fragment alpha levels.

    Refuses if:
    - a step's `target_alpha` disagrees with the family's recorded target;
    - a `scope_corrected` step's authoritative `alpha_now` dropped below the
      threshold `alpha` it was evaluated at (subgroup + gap tests need fresh
      re-evaluation); or
    - a `discovered=True` step no longer clears `alpha_now` (`p >= alpha_now`
      for SAFFRON/ADDIS, or `e < 1 / alpha_now` for e-LOND).
    """
    snap = pool.snapshot()
    eff_target = recorded_target if recorded_target is not None else float(pool.alpha)
    updated_steps: list[dict[str, Any]] = []
    for ev in fdr_events:
        algo = str(ev.get("algorithm", "saffron"))
        ev_target = float(ev.get("target_alpha", eff_target))
        if abs(ev_target - eff_target) > 1e-12:
            pool.restore(snap)
            return False, {
                "reason": "fdr_target_mismatch",
                "algorithm": algo,
                "expected_alpha": eff_target,
                "fragment_alpha": ev_target,
            }
        alpha_now = pool.peek_alpha()
        alpha_ev = float(ev.get("alpha", 0.0))
        disc_ev = bool(ev.get("discovered", False))
        scope_corr = bool(ev.get("scope_corrected", False))
        if algo == "e_lond":
            e_ev = float(ev.get("e", 0.0))
            if scope_corr and alpha_now < alpha_ev - 1e-12:
                pool.restore(snap)
                return False, {
                    "reason": "fdr_level_changed",
                    "algorithm": algo,
                    "e": round(e_ev, 6) if e_ev != float("inf") else "inf",
                    "alpha_fragment": round(alpha_ev, 6),
                    "alpha_now": round(alpha_now, 6),
                    "scope_corrected": True,
                }
            passes_now = (
                (alpha_now > 0.0)
                if e_ev == float("inf")
                else (e_ev * alpha_now >= 1.0 - 1e-12)
            )
            if disc_ev and not passes_now:
                pool.restore(snap)
                return False, {
                    "reason": "fdr_level_changed",
                    "algorithm": algo,
                    "e": round(e_ev, 6),
                    "e_threshold_now": round(1.0 / alpha_now, 6) if alpha_now > 0 else "inf",
                    "alpha_fragment": round(alpha_ev, 6),
                    "alpha_now": round(alpha_now, 6),
                }
            pool.observe(e_ev, discovered=disc_ev)
        else:
            p_ev = float(ev.get("p", 1.0))
            if scope_corr and alpha_now < alpha_ev - 1e-12:
                pool.restore(snap)
                return False, {
                    "reason": "fdr_level_changed",
                    "algorithm": algo,
                    "p": round(p_ev, 6),
                    "alpha_fragment": round(alpha_ev, 6),
                    "alpha_now": round(alpha_now, 6),
                    "scope_corrected": True,
                }
            if disc_ev and not (p_ev < alpha_now):
                pool.restore(snap)
                return False, {
                    "reason": "fdr_level_changed",
                    "algorithm": algo,
                    "p": round(p_ev, 6),
                    "alpha_fragment": round(alpha_ev, 6),
                    "alpha_now": round(alpha_now, 6),
                }
            pool.observe(p_ev, discovered=disc_ev)
        upd = dict(ev)
        upd["alpha"] = alpha_now
        upd["step"] = pool.steps
        upd["fdr_hat"] = round(pool.fdp_hat, 6)
        upd["discoveries"] = pool.discoveries
        if algo == "e_lond":
            e_thresh_now = (1.0 / alpha_now) if alpha_now > 0.0 else math.inf
            upd["e_threshold"] = (
                round(e_thresh_now, 6) if math.isfinite(e_thresh_now) else "inf"
            )
            if abs(alpha_now - alpha_ev) > 1e-12 and "e_threshold" in ev:
                upd["e_threshold_fragment"] = ev["e_threshold"]
        if abs(alpha_now - alpha_ev) > 1e-12:
            upd["alpha_fragment"] = alpha_ev
        updated_steps.append(upd)
    return True, {"updated_steps": updated_steps}


def apply_merged_fdr_step_to_detail(
    detail: dict[str, Any],
    last_fdr_step: dict[str, Any],
) -> dict[str, Any]:
    """Rewrite a verdict ``detail`` dict to reflect an authoritative merged ``fdr_step``.

    Updates ``alpha``, ``fdr_step``, ``fdr_hat``, ``fdr_step_index``, and (for
    ``e_lond``) ``e_threshold``. When ``alpha`` changed on merge or lock
    revalidation, flags stale fragment CIs and recomputes multi-metric per-metric
    thresholds, ``passed`` flags, ``winning_metrics``, ``blocking_metrics``, and
    ``composite_mean_only`` against the merged level.
    """
    det = dict(detail)
    merged_alpha = float(last_fdr_step["alpha"])
    algo = str(last_fdr_step.get("algorithm", "saffron"))
    alpha_changed = "alpha_fragment" in last_fdr_step and (
        abs(merged_alpha - float(last_fdr_step["alpha_fragment"])) > 1e-12
    )
    frag_alpha = float(last_fdr_step["alpha_fragment"]) if alpha_changed else merged_alpha

    det["alpha"] = round(merged_alpha, 6)
    e_thresh_now = (1.0 / merged_alpha) if merged_alpha > 0.0 else math.inf
    e_thresh_val: float | str = (
        round(e_thresh_now, 6) if math.isfinite(e_thresh_now) else "inf"
    )
    if algo == "e_lond":
        if alpha_changed and "e_threshold" in det:
            det["e_threshold_fragment"] = det["e_threshold"]
        det["e_threshold"] = e_thresh_val

    if alpha_changed:
        det["alpha_fragment"] = round(frag_alpha, 6)
        det["alpha_recomputed_on_merge"] = True
        if "ci" in det:
            det["ci_fragment"] = det.pop("ci")
        if "ci_level" in det:
            det["ci_level_fragment"] = det.pop("ci_level")
        det.pop("ci95", None)

    fstep_det = dict(det.get("fdr_step") or {})
    fstep_det.update({
        "algorithm": algo,
        "target_alpha": last_fdr_step.get("target_alpha"),
        "alpha": round(merged_alpha, 6),
        "step": last_fdr_step.get("step"),
        "fdr_hat": last_fdr_step.get("fdr_hat"),
        "discoveries": last_fdr_step.get("discoveries"),
        "discovered": last_fdr_step.get("discovered"),
    })
    if algo == "e_lond":
        fstep_det["e_threshold"] = e_thresh_val
    if alpha_changed:
        fstep_det["alpha_fragment"] = round(frag_alpha, 6)
    det["fdr_step"] = fstep_det
    det["fdr_hat"] = last_fdr_step.get("fdr_hat")
    det["fdr_step_index"] = last_fdr_step.get("step")

    if alpha_changed and det.get("mode") == "multi_metric" and isinstance(det.get("metrics"), list):
        policy = str(det.get("metric_policy", "iut"))
        raw_metrics = det["metrics"]
        metrics_list: list[Any] = [
            dict(ent) if isinstance(ent, dict) else ent for ent in raw_metrics
        ]
        by_name: dict[str, dict[str, Any]] = {
            str(ent["name"]): ent
            for ent in metrics_list
            if isinstance(ent, dict) and "name" in ent
        }
        dict_names = list(by_name.keys())
        sup_names = [k for k in dict_names if by_name[k].get("mode") != "non_inferior"]
        ni_names = [k for k in dict_names if by_name[k].get("mode") == "non_inferior"]

        for nm in dict_names:
            ent = by_name[nm]
            if "ci" in ent:
                ent["ci_fragment"] = ent.pop("ci")
            if "ci_level" in ent:
                ent["ci_level_fragment"] = ent.pop("ci_level")

        if algo == "e_lond":
            raw_metric_e = last_fdr_step.get("metric_e")
            if not isinstance(raw_metric_e, dict):
                raw_metric_e = {}

            def _e_num(nm: str) -> float:
                raw_e = raw_metric_e.get(nm, by_name[nm].get("e", 0.0))
                return math.inf if raw_e == "inf" else float(raw_e)

            for nm in ni_names:
                ent = by_name[nm]
                ev_num = _e_num(nm)
                ent["e_threshold"] = e_thresh_val
                ent["alpha_threshold"] = round(merged_alpha, 6)
                ent["passed"] = (math.isinf(ev_num) and merged_alpha > 0.0) or (
                    ev_num * merged_alpha >= 1.0 - 1e-12
                )
            if policy == "iut":
                for nm in sup_names:
                    ent = by_name[nm]
                    ev_num = _e_num(nm)
                    ent["e_threshold"] = e_thresh_val
                    ent["alpha_threshold"] = round(merged_alpha, 6)
                    ent["passed"] = (math.isinf(ev_num) and merged_alpha > 0.0) or (
                        ev_num * merged_alpha >= 1.0 - 1e-12
                    )
                det["winning_metrics"] = [nm for nm in dict_names if by_name[nm].get("passed")]
                det["blocking_metrics"] = [nm for nm in dict_names if not by_name[nm].get("passed")]
            else:
                n_sup = len(sup_names)
                ordered_sup = sorted(sup_names, key=lambda nm: (-_e_num(nm), nm))
                step_open = True
                for rank, nm in enumerate(ordered_sup):
                    mult_factor = n_sup - rank
                    ev_num = _e_num(nm)
                    e_req = mult_factor * e_thresh_now
                    passed = step_open and (
                        (math.isinf(ev_num) and merged_alpha > 0.0)
                        or (ev_num * merged_alpha >= mult_factor - 1e-12)
                    )
                    if not passed:
                        step_open = False
                    ent = by_name[nm]
                    ent["holm_rank"] = rank + 1
                    ent["e_threshold"] = round(e_req, 6) if math.isfinite(e_req) else "inf"
                    ent["alpha_threshold"] = round(merged_alpha / mult_factor, 6)
                    ent["passed"] = passed
                winning = [nm for nm in sup_names if by_name[nm].get("passed")]
                ni_blocking = [nm for nm in ni_names if not by_name[nm].get("passed")]
                sup_es = [_e_num(nm) for nm in sup_names]
                e_sup_mean = (
                    math.inf
                    if any(math.isinf(v) for v in sup_es)
                    else (sum(sup_es) / n_sup if n_sup else 0.0)
                )
                sup_mean_passes = (math.isinf(e_sup_mean) and merged_alpha > 0.0) or (
                    e_sup_mean * merged_alpha >= 1.0 - 1e-12
                )
                sup_blocking = [] if sup_mean_passes else list(sup_names)
                det["winning_metrics"] = winning
                det["blocking_metrics"] = ni_blocking + sup_blocking
                gate_passed = (len(ni_blocking) == 0) and sup_mean_passes
                if gate_passed and not winning:
                    det["composite_mean_only"] = True
                    det["winning_metrics_note"] = (
                        "at least one superiority metric won (mean e-value cleared 1/alpha_t), "
                        "but no individual metric cleared e-Holm step-down"
                    )
                else:
                    det.pop("composite_mean_only", None)
                    det.pop("winning_metrics_note", None)
        else:
            raw_metric_p = last_fdr_step.get("metric_p_effective")
            if not isinstance(raw_metric_p, dict):
                raw_metric_p = {}

            def _p_num(nm: str) -> float:
                return float(raw_metric_p.get(nm, by_name[nm].get("p_effective", 1.0)))

            for nm in ni_names:
                ent = by_name[nm]
                p_eff = _p_num(nm)
                ent["alpha_threshold"] = round(merged_alpha / 2.0, 6)
                ent["alpha_two_sided"] = round(merged_alpha, 6)
                ent["passed"] = p_eff < merged_alpha
            if policy == "iut":
                for nm in sup_names:
                    ent = by_name[nm]
                    p_pos = _p_num(nm)
                    ent["alpha_threshold"] = round(merged_alpha, 6)
                    ent["passed"] = p_pos < merged_alpha
                det["winning_metrics"] = [nm for nm in dict_names if by_name[nm].get("passed")]
                det["blocking_metrics"] = [nm for nm in dict_names if not by_name[nm].get("passed")]
            else:
                n_sup = len(sup_names)
                has_full_p = all(nm in raw_metric_p for nm in sup_names)
                if not has_full_p and all(
                    isinstance(by_name[nm].get("holm_rank"), int) for nm in sup_names
                ):
                    ordered_sup = sorted(
                        sup_names, key=lambda nm: (int(by_name[nm]["holm_rank"]), nm)
                    )
                else:
                    ordered_sup = sorted(sup_names, key=lambda nm: (_p_num(nm), nm))
                running_adj = 0.0
                step_open = True
                for rank, nm in enumerate(ordered_sup):
                    mult_factor = n_sup - rank
                    p_pos = _p_num(nm)
                    adj_p = min(1.0, max(running_adj, mult_factor * p_pos))
                    running_adj = adj_p
                    thresh = merged_alpha / mult_factor
                    passed = step_open and (p_pos < thresh)
                    if not passed:
                        step_open = False
                    ent = by_name[nm]
                    if has_full_p or "p_adjusted" not in ent:
                        ent["p_adjusted"] = round(adj_p, 6)
                    if has_full_p or "holm_rank" not in ent:
                        ent["holm_rank"] = rank + 1
                    ent["alpha_threshold"] = round(thresh, 6)
                    ent["passed"] = passed
                winning = [nm for nm in sup_names if by_name[nm].get("passed")]
                ni_blocking = [nm for nm in ni_names if not by_name[nm].get("passed")]
                sup_blocking = [] if winning else list(sup_names)
                det["winning_metrics"] = winning
                det["blocking_metrics"] = ni_blocking + sup_blocking

        det["metrics"] = metrics_list

    return det


def policies_from_ledger(path: str | Path) -> dict[str, dict[str, Any]]:
    """Rebuild the admission policy stored for each currently committed
    artifact (mode, margin, guardrails). Old ledger entries without a stored
    policy are omitted so `Gate.audit()` knows to fall back with a warning."""
    policies: dict[str, dict[str, Any]] = {}
    for ev in read_ledger(path):
        kind = ev.get("event")
        if kind == "verdict":
            verdict = ev.get("verdict")
            art = ev.get("artifact") or {}
            aid = art.get("id", "")
            if verdict in ("commit", "scope_correct") and aid:
                pol = ev.get("policy")
                if isinstance(pol, dict):
                    policies[aid] = pol
                else:
                    policies.pop(aid, None)
        elif kind == "revoke":
            policies.pop(ev.get("artifact_id", ""), None)
    return policies


NON_DEFERABLE_REASONS: frozenset[str] = frozenset(
    {"family_budget_exhausted", "fdr_level_changed", "fdr_target_mismatch"}
)


def lifecycle_from_ledger(path: str | Path) -> dict[str, Any]:
    """Rebuild the G3 lifecycle sets the way committed_from_ledger rebuilds
    the committed set: promoted partners, recorded interactions, revocations,
    rejected ids, and artifacts still deferred awaiting a partner, with the
    retry count their deferred_retry events recorded."""
    out: dict[str, Any] = {
        "revoked": [],
        "promoted_via": {},
        "interactions": [],
        "rejected": set(),
        "deferred": [],
        "deferred_policies": {},
    }
    deferred: dict[str, list] = {}
    deferred_policies: dict[str, dict[str, Any]] = {}
    for ev in read_ledger(path):
        kind = ev.get("event")
        if kind == "verdict":
            art = ev.get("artifact") or {}
            aid = art.get("id", "")
            det = ev.get("detail") or {}
            verdict = ev.get("verdict")
            if verdict in ("commit", "scope_correct"):
                deferred.pop(aid, None)
                deferred_policies.pop(aid, None)
                if det.get("via_deferred") and det.get("partner"):
                    out["promoted_via"][aid] = det["partner"]
            elif verdict == "reject":
                if aid:
                    out["rejected"].add(aid)
                deferred.pop(aid, None)
                deferred_policies.pop(aid, None)
            elif verdict == "abstain_with_record":
                if (
                    aid
                    and art.get("serializable", True)
                    and det.get("reason") not in NON_DEFERABLE_REASONS
                ):
                    deferred[aid] = [Mutation.from_dict(art), 0]
                    pol = ev.get("policy")
                    if isinstance(pol, dict):
                        deferred_policies[aid] = pol
                    else:
                        deferred_policies.pop(aid, None)
        elif kind == "revoke":
            aid = ev.get("artifact_id", "")
            if aid not in out["revoked"]:
                out["revoked"].append(aid)
            deferred.pop(aid, None)
            deferred_policies.pop(aid, None)
        elif kind == "deferred_retry":
            entry = deferred.get(ev.get("artifact_id", ""))
            if entry is not None:
                entry[1] += 1
        elif kind == "interaction":
            pair = ev.get("pair")
            if pair and pair not in out["interactions"]:
                out["interactions"].append(pair)
    out["deferred"] = list(deferred.values())
    out["deferred_policies"] = deferred_policies
    return out


# ---------------------------------------------------------------------------
# Cross-PR ledger fragments (keyed by PR number + mutation ID, replayed on main)
# ---------------------------------------------------------------------------

FRAGMENT_SCHEMA_VERSION = 1


def _validate_pr_number(pr_number: int | str) -> int:
    if isinstance(pr_number, bool):
        raise InputError(f"pr_number must be a positive integer, got {pr_number!r}")
    try:
        num = int(str(pr_number).strip())
    except ValueError as e:
        raise InputError(f"pr_number must be a positive integer, got {pr_number!r}") from e
    if num <= 0:
        raise InputError(f"pr_number must be a positive integer, got {pr_number!r}")
    return num


def fragment_key(pr_number: int | str, mutation_id: str) -> str:
    """Stable identity for a PR ledger fragment: PR number + mutation ID
    (never commit SHA, which changes on rebase or force-push)."""
    num = _validate_pr_number(pr_number)
    if not isinstance(mutation_id, str) or not mutation_id.strip():
        raise InputError(f"mutation_id must be a non-empty string, got {mutation_id!r}")
    return f"pr-{num}:{mutation_id}"


def fragment_filename(pr_number: int | str, mutation_id: str) -> str:
    """Deterministic, filesystem-safe filename for a PR fragment keyed by
    PR number + mutation ID. Rebasing or force-pushing the same PR overwrites
    the same fragment file instead of creating duplicates."""
    num = _validate_pr_number(pr_number)
    if not isinstance(mutation_id, str) or not mutation_id.strip():
        raise InputError(f"mutation_id must be a non-empty string, got {mutation_id!r}")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", mutation_id.strip()).strip("._-") or "mut"
    slug = slug[:40]
    digest = hashlib.sha256(mutation_id.encode("utf-8")).hexdigest()[:8]
    return f"pr-{num}-{slug}-{digest}.json"


def build_fragment(
    *,
    mutation_id: str,
    family: str,
    wealth: float,
    events: list[dict[str, Any]],
    pr_number: int | str | None = None,
) -> dict[str, Any]:
    """Construct a deterministic, serializable cross-PR ledger fragment."""
    frag: dict[str, Any] = {
        "schema_version": FRAGMENT_SCHEMA_VERSION,
        "mutation_id": mutation_id,
        "family": family,
        "wealth": float(wealth),
        "events": events,
    }
    if pr_number is not None:
        num = _validate_pr_number(pr_number)
        frag["pr_number"] = num
        frag["fragment_key"] = fragment_key(num, mutation_id)
    return frag


def write_fragment(
    dest: str | Path,
    fragment: dict[str, Any],
    *,
    is_dir: bool = False,
) -> Path:
    """Write a PR ledger fragment JSON to a file path or auto-named inside a directory.
    Always requires canonical PR number + mutation ID identity."""
    pr_raw = fragment.get("pr_number")
    if pr_raw is None:
        raise InputError("--pr-number is required for all PR ledger fragments")
    pr_num = _validate_pr_number(pr_raw)
    mid = str(fragment.get("mutation_id", ""))
    fkey = fragment_key(pr_num, mid)
    frag_out = {**fragment, "pr_number": pr_num, "fragment_key": fkey}
    p = Path(dest)
    if is_dir or (p.exists() and p.is_dir()):
        p.mkdir(parents=True, exist_ok=True)
        out_path = p / fragment_filename(pr_num, mid)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        out_path = p
    out_path.write_text(json.dumps(frag_out, indent=2) + "\n", encoding="utf-8")
    return out_path


def read_fragment(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"fragment {p}: no such file")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise InputError(f"fragment {p}: invalid JSON ({e})") from e
    if not isinstance(data, dict):
        raise InputError(f"fragment {p}: expected a JSON object")
    if data.get("schema_version") != FRAGMENT_SCHEMA_VERSION:
        raise InputError(
            f"fragment {p}: unsupported schema_version {data.get('schema_version')!r}"
        )
    if data.get("pr_number") is None:
        raise InputError(f"fragment {p}: missing required 'pr_number'")
    pr_num = _validate_pr_number(data["pr_number"])
    mid = data.get("mutation_id")
    if not isinstance(mid, str) or not mid.strip():
        raise InputError(f"fragment {p}: missing required 'mutation_id'")
    expected_key = fragment_key(pr_num, mid)
    if data.get("fragment_key") is not None and data["fragment_key"] != expected_key:
        raise InputError(
            f"fragment {p}: fragment_key {data['fragment_key']!r} does not match {expected_key!r}"
        )
    data = {**data, "pr_number": pr_num, "fragment_key": expected_key}
    if not isinstance(data.get("events"), list):
        raise InputError(f"fragment {p}: missing 'events' list")
    if not isinstance(data.get("family"), str) or not data["family"]:
        raise InputError(f"fragment {p}: missing 'family'")
    if "wealth" not in data:
        raise InputError(f"fragment {p}: missing 'wealth'")
    try:
        w = float(data["wealth"])
    except (TypeError, ValueError) as e:
        raise InputError(f"fragment {p}: invalid 'wealth' ({data['wealth']!r})") from e
    if w <= 0.0:
        raise InputError(f"fragment {p}: 'wealth' must be > 0, got {w}")
    return data


def _expand_fragment_paths(sources: Sequence[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for src in sources:
        p = Path(src)
        if p.is_dir():
            dir_files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix == ".json")
            if len(dir_files) > 1:
                raise InputError(
                    f"fragment directory {p} contains {len(dir_files)} fragments without an "
                    "authoritative merge order; pass explicit fragment paths in merge order"
                )
            paths.extend(dir_files)
        elif p.is_file():
            paths.append(p)
        else:
            raise InputError(f"fragment path not found: {p}")
    return paths


def merge_fragments(
    ledger_path: str | Path,
    sources: Sequence[str | Path],
    *,
    wealth: float | None = None,
    delete_merged: bool = False,
    strict_panel_disjoint: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Replay PR ledger fragments into `ledger_path` in merge order under
    `ledger_lock`.

    Two PRs evaluated in read-only mode against the same main ledger can both
    see the same remaining alpha or online-FDR step level. Replaying fragments
    in merge order catches that race:
    - AlphaPool fragments that no longer fit the remaining family budget are
      REFUSED without writing any events.
    - SAFFRON / e-LOND fragments are re-decided against the authoritative
      merge-order `alpha_now` (`p < alpha_now` or `e >= 1 / alpha_now`),
      refusing stale commits (`fdr_level_changed`) and writing true merge-order
      `alpha`, `step`, `fdr_hat`, and `discoveries` into `ledger.jsonl`.
    - Under SAFFRON, task-ID overlap is checked against **every** earlier entry
      in the same family (warning by default; refusing when
      `strict_panel_disjoint=True`).
    """
    frag_paths = _expand_fragment_paths(sources)
    loaded = [(fp, read_fragment(fp)) for fp in frag_paths]

    merged: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    with ledger_lock(ledger_path):
        existing_events = read_ledger(ledger_path)
        all_events = list(existing_events)
        already_keys: set[str] = {
            str(ev["fragment_key"])
            for ev in existing_events
            if ev.get("fragment_key")
        }
        pools: dict[str, dict[str, Any]] = {}
        fdr_pools: dict[tuple[str, str], tuple[Any, float | None]] = {}

        def _get_fdr_pool(family: str, algo: str, target_alpha: float) -> tuple[Any, float | None]:
            key = (family, algo)
            if key not in fdr_pools:
                fdr_pools[key] = (_new_fdr_pool(algo, target_alpha), None)
            return fdr_pools[key]

        for ev in existing_events:
            kind = ev.get("event")
            if kind in ("look_spend", "look_refund"):
                st = pools.setdefault(ev["family"], {"spent": 0.0, "looks": 0})
                if kind == "look_spend":
                    st["spent"] += float(ev["alpha"])
                    st["looks"] += 1
                else:
                    st["spent"] = max(0.0, st["spent"] - float(ev["alpha"]))
            elif kind == "fdr_step":
                fam_ev = str(ev["family"])
                algo = str(ev.get("algorithm", "saffron"))
                t_alpha = float(ev.get("target_alpha", 0.05))
                fp_obj, rec_t = _get_fdr_pool(fam_ev, algo, t_alpha)
                if rec_t is None:
                    fdr_pools[(fam_ev, algo)] = (fp_obj, t_alpha)
                _observe_fdr_event(fp_obj, ev)

        for fp, frag in loaded:
            fam = frag["family"]
            mid = str(frag.get("mutation_id", ""))
            pr_num = frag.get("pr_number")
            fkey = frag.get("fragment_key") or (
                fragment_key(pr_num, mid) if pr_num is not None and mid else None
            )
            if fkey and fkey in already_keys:
                skipped.append({
                    "path": str(fp),
                    "pr_number": pr_num,
                    "mutation_id": mid,
                    "family": fam,
                    "reason": "already_merged",
                })
                continue

            eff_wealth = float(wealth) if wealth is not None else float(frag["wealth"])
            st = pools.setdefault(fam, {"spent": 0.0, "looks": 0})
            sim_spent = float(st["spent"])
            sim_looks = int(st["looks"])
            fits = True
            refuse_info: dict[str, Any] = {}
            fdr_snaps: dict[tuple[str, str], tuple[dict[str, Any], float | None]] = {}
            updated_fdr_by_index: dict[int, dict[str, Any]] = {}

            for ev in frag["events"]:
                kind = ev.get("event")
                if kind == "look_spend":
                    alpha_ev = float(ev["alpha"])
                    rem = eff_wealth - sim_spent
                    if rem < alpha_ev - 1e-12:
                        fits = False
                        refuse_info = {
                            "reason": "family_budget_exhausted",
                            "remaining": round(max(0.0, rem), 6),
                            "needed": round(alpha_ev, 6),
                            "wealth": eff_wealth,
                        }
                        break
                    sim_spent += alpha_ev
                    sim_looks += 1
                elif kind == "look_refund":
                    sim_spent = max(0.0, sim_spent - float(ev["alpha"]))

            panel_overlap_info: dict[str, Any] | None = None
            has_saffron = any(
                ev.get("event") == "fdr_step" and str(ev.get("algorithm", "saffron")) == "saffron"
                for ev in frag["events"]
            )
            if fits and has_saffron:
                for ev in frag["events"]:
                    p_rec = _extract_panel_from_event(ev)
                    if p_rec and isinstance(p_rec.get("task_ids"), list):
                        panel_overlap_info = check_panel_overlap(all_events, fam, p_rec["task_ids"])
                        if panel_overlap_info is not None:
                            break
                if panel_overlap_info is not None and strict_panel_disjoint:
                    fits = False
                    refuse_info = {
                        "reason": "panel_overlap",
                        "panel_overlap": panel_overlap_info,
                    }

            if fits:
                fdr_by_algo: dict[str, list[tuple[int, dict[str, Any]]]] = {}
                for idx, ev in enumerate(frag["events"]):
                    if ev.get("event") == "fdr_step":
                        algo = str(ev.get("algorithm", "saffron"))
                        fdr_by_algo.setdefault(algo, []).append((idx, ev))
                for algo, indexed_evs in fdr_by_algo.items():
                    fevs = [ev for _, ev in indexed_evs]
                    t_alpha = float(fevs[0].get("target_alpha", 0.05))
                    key = (fam, algo)
                    fp_obj, rec_t = _get_fdr_pool(fam, algo, t_alpha)
                    if key not in fdr_snaps:
                        fdr_snaps[key] = (fp_obj.snapshot(), rec_t)
                    ok, info = validate_and_apply_fdr_steps(fp_obj, rec_t, fevs)
                    if not ok:
                        fits = False
                        refuse_info = info
                        break
                    upd_list = info.get("updated_steps") or fevs
                    for (idx, _), upd in zip(indexed_evs, upd_list, strict=True):
                        updated_fdr_by_index[idx] = upd
                    if rec_t is None:
                        fdr_pools[key] = (fp_obj, t_alpha)

            if not fits:
                for key, (snap, old_rec) in fdr_snaps.items():
                    fp_obj, _ = fdr_pools[key]
                    fp_obj.restore(snap)
                    fdr_pools[key] = (fp_obj, old_rec)
                refused.append({
                    "path": str(fp),
                    "pr_number": pr_num,
                    "mutation_id": mid,
                    "family": fam,
                    **refuse_info,
                })
                continue

            last_fdr_step: dict[str, Any] | None = (
                updated_fdr_by_index[max(updated_fdr_by_index)]
                if updated_fdr_by_index
                else None
            )
            verdict_val = ""
            for idx, ev in enumerate(frag["events"]):
                if idx in updated_fdr_by_index:
                    ev_copy = dict(updated_fdr_by_index[idx])
                else:
                    ev_copy = dict(ev)
                if ev_copy.get("event") == "verdict":
                    verdict_val = str(ev_copy.get("verdict", ""))
                    if isinstance(ev_copy.get("detail"), dict):
                        det = dict(ev_copy["detail"])
                        det.pop("provisional", None)
                        if last_fdr_step is not None:
                            det = apply_merged_fdr_step_to_detail(det, last_fdr_step)
                        if panel_overlap_info is not None:
                            det["panel_overlap"] = panel_overlap_info
                        ev_copy["detail"] = det
                    if pr_num is not None:
                        ev_copy["pr_number"] = pr_num
                    if fkey:
                        ev_copy["fragment_key"] = fkey
                _append(ledger_path, ev_copy)
                all_events.append(ev_copy)

            st["spent"] = sim_spent
            st["looks"] = sim_looks
            if fkey:
                already_keys.add(fkey)
            merged_rec: dict[str, Any] = {
                "path": str(fp),
                "pr_number": pr_num,
                "mutation_id": mid,
                "family": fam,
                "verdict": verdict_val,
            }
            if last_fdr_step is not None:
                merged_rec["alpha_merged"] = round(float(last_fdr_step["alpha"]), 6)
                merged_rec["fdr_hat"] = last_fdr_step.get("fdr_hat")
                merged_rec["step"] = last_fdr_step.get("step")
            if panel_overlap_info is not None:
                merged_rec["panel_overlap"] = panel_overlap_info
            merged.append(merged_rec)

    if delete_merged:
        for item in merged:
            Path(item["path"]).unlink(missing_ok=True)

    return {"merged": merged, "refused": refused, "skipped": skipped}
