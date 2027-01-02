"""Reproducible offline benchmark: Naive vs AlphaPool vs SAFFRON vs e-LOND (Xu & Ramdas 2024)
across long-running PR streams under both independent and shared-panel correlated PRs,
reporting both empirical FDR and power (including at n = 24 where betting e-values are
noticeably more conservative than fixed-n sign-flip p-values).

Zero API calls; runs in a few seconds and writes benchmarks/online-fdr/results/summary.json.

Usage:
    python benchmarks/online-fdr/run_benchmark.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from gateadapt.models import Task
from gateadapt.multiplicity import ELOND, SAFFRON, AlphaPool
from gateadapt.stats import betting_superiority_e, eval_pair

RESULTS_PATH = Path(__file__).parent / "results" / "summary.json"


def _paired_binary_obs(
    rng: random.Random,
    tasks: list[Task],
    base_probs: list[float],
    delta: float,
    *,
    shared_base_outcomes: list[int] | None = None,
    shared_noise: list[float] | None = None,
    corr_weight: float = 0.0,
) -> tuple[float, float, float]:
    """Simulate one paired binary PR evaluation and return (diff, two_sided_sign_test_p, betting_e)."""
    pairs: dict[str, tuple[float, float]] = {}
    for i, t in enumerate(tasks):
        p_b = base_probs[i]
        b = (
            shared_base_outcomes[i]
            if shared_base_outcomes is not None
            else (1 if rng.random() < p_b else 0)
        )
        if shared_noise is not None and corr_weight > 0.0:
            u_ind = rng.gauss(0.0, 1.0)
            z = corr_weight * shared_noise[i] + math.sqrt(max(0.0, 1.0 - corr_weight**2)) * u_ind
            p_m = min(max(p_b + delta, 0.01), 0.99)
            u_m = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
            m = 1 if u_m < p_m else 0
        else:
            p_m = min(max(p_b + delta, 0.0), 1.0)
            m = 1 if rng.random() < p_m else 0
        pairs[t.id] = (float(b), float(m))
    res = eval_pair(tasks, lambda task: pairs[task.id])
    e_sup = betting_superiority_e(res) if res.diff > 0.0 else 0.0
    return res.diff, res.p, e_sup


def _run_regime(
    *,
    regime: str,
    n_streams: int = 200,
    n_prs: int = 60,
    n_tasks: int = 60,
    true_frac: float = 0.10,
    true_delta: float = 0.30,
    alpha: float = 0.05,
    corr_weight: float = 0.0,
    seed: int = 2026,
) -> dict:
    rng = random.Random(seed)
    n_true = round(n_prs * true_frac)
    tasks = [Task(id=f"task-{i:04d}", tags={}) for i in range(n_tasks)]

    policies = ("naive", "alpha_pool", "saffron", "e_lond")
    totals = {
        pol: {
            "fdr_sum": 0.0,
            "fwer_hits": 0,
            "true_commits": 0,
            "false_commits": 0,
            "blocked": 0,
            "total_true": 0,
            "total_null": 0,
        }
        for pol in policies
    }

    for _ in range(n_streams):
        is_true = [True] * n_true + [False] * (n_prs - n_true)
        rng.shuffle(is_true)
        base_probs = [0.40 for _ in range(n_tasks)]
        shared_base = (
            [1 if rng.random() < base_probs[i] else 0 for i in range(n_tasks)]
            if corr_weight > 0.0
            else None
        )
        shared_noise = [rng.gauss(0.0, 1.0) for _ in range(n_tasks)] if corr_weight > 0.0 else None

        # Evaluate the same PR stream under all 4 policies for a paired comparison
        stream_obs = [
            _paired_binary_obs(
                rng,
                tasks,
                base_probs,
                true_delta if truth else 0.0,
                shared_base_outcomes=shared_base,
                shared_noise=shared_noise,
                corr_weight=corr_weight,
            )
            for truth in is_true
        ]

        # 1. Naive (uncorrected alpha every PR)
        n_tp = n_fp = 0
        for truth, (diff, p, _e) in zip(is_true, stream_obs, strict=True):
            if diff > 0 and p < alpha:
                if truth:
                    n_tp += 1
                else:
                    n_fp += 1
        st = totals["naive"]
        st["true_commits"] += n_tp
        st["false_commits"] += n_fp
        st["fwer_hits"] += 1 if n_fp > 0 else 0
        st["fdr_sum"] += n_fp / max(n_tp + n_fp, 1)
        st["total_true"] += n_true
        st["total_null"] += n_prs - n_true

        # 2. AlphaPool (default wealth=2*alpha=0.10, looks=2 -> share=0.05; FWER-style cap)
        ap = AlphaPool(wealth=2.0 * alpha, looks=2)
        ap_tp = ap_fp = ap_blk = 0
        for truth, (diff, p, _e) in zip(is_true, stream_obs, strict=True):
            a_t = ap.allocate()
            if a_t <= 0.0:
                ap_blk += 1
                continue
            ap.spend(a_t)
            if diff > 0 and p < a_t:
                ap.refund(a_t)
                if truth:
                    ap_tp += 1
                else:
                    ap_fp += 1
            elif diff < 0 and p < a_t:
                ap.refund(a_t)
        st = totals["alpha_pool"]
        st["true_commits"] += ap_tp
        st["false_commits"] += ap_fp
        st["blocked"] += ap_blk
        st["fwer_hits"] += 1 if ap_fp > 0 else 0
        st["fdr_sum"] += ap_fp / max(ap_tp + ap_fp, 1)
        st["total_true"] += n_true
        st["total_null"] += n_prs - n_true

        # 3. SAFFRON (online FDR at target alpha=0.05, tau=1.0, lam=0.5)
        sf = SAFFRON(alpha=alpha)
        sf_tp = sf_fp = 0
        for truth, (diff, p, _e) in zip(is_true, stream_obs, strict=True):
            a_t = sf.peek_alpha()
            discovered = diff > 0 and p < a_t
            sf.observe(p, discovered=discovered)
            if discovered:
                if truth:
                    sf_tp += 1
                else:
                    sf_fp += 1
        st = totals["saffron"]
        st["true_commits"] += sf_tp
        st["false_commits"] += sf_fp
        st["fwer_hits"] += 1 if sf_fp > 0 else 0
        st["fdr_sum"] += sf_fp / max(sf_tp + sf_fp, 1)
        st["total_true"] += n_true
        st["total_null"] += n_prs - n_true

        # 4. e-LOND (Xu & Ramdas 2024: arbitrary-dependence online FDR on true betting e-values)
        el = ELOND(alpha=alpha)
        el_tp = el_fp = 0
        for truth, (diff, _p, e_sup) in zip(is_true, stream_obs, strict=True):
            a_t = el.peek_alpha()
            discovered = diff > 0 and (
                (math.isinf(e_sup) and a_t > 0.0) or (e_sup * a_t >= 1.0 - 1e-12)
            )
            el.observe(e_sup, discovered=discovered)
            if discovered:
                if truth:
                    el_tp += 1
                else:
                    el_fp += 1
        st = totals["e_lond"]
        st["true_commits"] += el_tp
        st["false_commits"] += el_fp
        st["fwer_hits"] += 1 if el_fp > 0 else 0
        st["fdr_sum"] += el_fp / max(el_tp + el_fp, 1)
        st["total_true"] += n_true
        st["total_null"] += n_prs - n_true

    out_pols = {}
    for pol, st in totals.items():
        out_pols[pol] = {
            "empirical_fdr": round(st["fdr_sum"] / n_streams, 4),
            "empirical_fwer": round(st["fwer_hits"] / n_streams, 4),
            "power": round(st["true_commits"] / st["total_true"], 4),
            "mean_true_commits": round(st["true_commits"] / n_streams, 2),
            "mean_false_commits": round(st["false_commits"] / n_streams, 3),
            "pct_prs_blocked_by_budget": round(100.0 * st["blocked"] / (n_streams * n_prs), 1),
        }
    return {
        "regime": regime,
        "config": {
            "n_streams": n_streams,
            "n_prs": n_prs,
            "n_tasks": n_tasks,
            "true_frac": true_frac,
            "true_delta": true_delta,
            "alpha": alpha,
            "corr_weight": corr_weight,
            "seed": seed,
        },
        "policies": out_pols,
    }


def main() -> None:
    indep = _run_regime(regime="independent_prs_n60", n_tasks=60, corr_weight=0.0, seed=2026)
    corr = _run_regime(regime="correlated_shared_dev_prs_n60", n_tasks=60, corr_weight=0.8, seed=2027)
    indep_n24 = _run_regime(regime="independent_prs_n24", n_tasks=24, corr_weight=0.0, seed=2028)
    corr_n24 = _run_regime(regime="correlated_shared_dev_prs_n24", n_tasks=24, corr_weight=0.8, seed=2029)
    payload = {
        "independent": indep,
        "correlated": corr,
        "independent_n24": indep_n24,
        "correlated_n24": corr_n24,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
