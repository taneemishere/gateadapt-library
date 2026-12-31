"""Tests for v0.10.0:
1. Exact sign-flip permutation test replacing single-trial continuous paired z-test.
2. Multi-process lock-and-merge EpisodeCache.
3. Paired-design gateadapt power (--rho and pilot --baseline/--candidate).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from gateadapt import PairedResult, Task, eval_pair, tasks_needed
from gateadapt.cache import EpisodeCache
from gateadapt.cli import main


def test_single_trial_continuous_uses_sign_flip_exact_and_mc():
    """Single-trial continuous superiority uses exact sign-flip for m <= 20
    and Phipson-Smyth (b+1)/(B+1) MC above 20, never the asymptotic z-test."""
    # Exact small-m case: 10 continuous diffs all +0.2 -> p = 2 * 2^-10 = 1/512
    tasks_small = [Task(id=f"t{i}", tags={}, data={}) for i in range(10)]
    res_small = eval_pair(tasks_small, lambda _: (0.4, 0.6))
    assert not res_small.binary
    assert res_small.decides_by_sign_flip
    assert res_small.p == pytest.approx(2.0 / (1 << 10))
    lo, hi = res_small.ci(level=0.95)
    assert lo > 0 and lo <= res_small.diff <= hi

    # Larger m > 20 case: deterministic Phipson-Smyth MC (b + 1) / (B + 1)
    tasks_big = [Task(id=f"t{i}", tags={}, data={}) for i in range(30)]
    res_big = eval_pair(tasks_big, lambda _: (0.3, 0.7))
    assert res_big.decides_by_sign_flip
    assert res_big.p == pytest.approx(1.0 / 10001.0)
    lo_b, hi_b = res_big.ci(level=0.95)
    assert lo_b > 0 and lo_b <= res_big.diff <= hi_b


def test_sign_flip_p_and_ci_invariant_to_task_order_above_20():
    """Reordering identical continuous pairs with m > 20 must produce the exact
    same p-value and CI (Devin Review regression)."""
    from gateadapt.stats import sign_flip_ci, sign_flip_p

    d1 = [x / 8.0 for x in [-2, 2, 1, 1, 2, 2, -2, 2, 2, 2, 2, 1, -1, 1, 2, -3, -2, 1, 2, 3, 2]]
    d2 = [x / 8.0 for x in [2, 2, 2, 2, 3, 2, 1, 1, 2, 2, 2, -2, -1, 1, 2, -3, 1, -2, -2, 2, 1]]
    assert sorted(d1) == sorted(d2)
    assert sign_flip_p(d1) == sign_flip_p(d2)
    assert sign_flip_ci(d1, level=0.95) == sign_flip_ci(d2, level=0.95)


def test_sign_flip_ci_exact_endpoints_for_15_to_20_pairs():
    """For 15-20 pairs, sign_flip_ci uses exact tail inversion so unrejected
    nonzero hypothesized effects remain inside the CI (Devin Review regression)."""
    from gateadapt.stats import sign_flip_ci

    diffs = [-0.5] * 8 + [0.5] * 8
    lo, hi = sign_flip_ci(diffs, level=0.95)
    assert lo < -0.25001 and hi > 0.25001


def test_sign_flip_p_counts_equal_magnitude_ties_accurately():
    """300 paired scores with 167 of +0.7 and 133 of -0.7 must count all exact
    sign-count ties via math.fsum, while distinguishable near-ties do not enter
    the tail."""
    from gateadapt.stats import sign_flip_p

    diffs = [0.7] * 167 + [-0.7] * 133
    assert sign_flip_p(diffs) > 0.05

    near_tie = [-0.5] * 7 + [0.5] * 15 + [0.500000000003] * 2
    assert sign_flip_p(near_tie) < 0.05


def test_sign_flip_ci_mirrors_and_holds_coverage_above_20():
    """Swapping baseline and candidate (negating all diffs) reflects sign_flip_ci
    endpoints exactly, and union-envelope mirroring preserves nominal coverage."""
    from gateadapt.stats import sign_flip_ci

    diffs = [-0.25] * 10 + [0.5] * 10 + [0.125]
    lo, hi = sign_flip_ci(diffs, level=0.95)
    lo_rev, hi_rev = sign_flip_ci([-d for d in diffs], level=0.95)
    assert lo_rev == pytest.approx(-hi, abs=1e-12)
    assert hi_rev == pytest.approx(-lo, abs=1e-12)

    # Nonzero-effect coverage regression: 136 tasks with 55 gains of 0.75 and 81 of 0.50
    # must retain the true mean 0.625 inside the 97.5% CI.
    d136 = [0.75] * 55 + [0.50] * 81
    lo136, hi136 = sign_flip_ci(d136, level=0.975)
    assert lo136 <= 0.625 <= hi136

    # Strict SAFFRON look alpha between 2/10001 and 2/5001 (e.g. 0.000311):
    # 30 consistent +0.5 gains must produce informative bounds, not [1e-9, 1.0].
    lo_strict, hi_strict = sign_flip_ci([0.5] * 30, level=1.0 - 0.000311)
    assert lo_strict == pytest.approx(0.5)
    assert hi_strict == pytest.approx(0.5)


def test_continuous_sign_flip_calibration_under_exchangeability():
    """Under per-task arm exchangeability on heavy-tailed/skewed continuous scores
    (where paired z-test drifts), empirical Type-I error holds <= alpha."""
    rng = random.Random(12345)
    n_trials = 250
    alpha = 0.05
    rejects = 0
    tasks = [Task(id=f"t{i}", tags={}, data={}) for i in range(12)]
    for _ in range(n_trials):
        # Heavy-tailed bimodal continuous scores with exchangeable arms per task
        pairs = []
        for _i in range(12):
            a = 0.95 if rng.random() < 0.15 else rng.uniform(0.0, 0.25)
            b = 0.95 if rng.random() < 0.15 else rng.uniform(0.0, 0.25)
            pairs.append((a, b))
        it_p = iter(pairs)
        res = eval_pair(tasks, lambda _t, _it=it_p: next(_it))
        if res.p < alpha:
            rejects += 1
    rate = rejects / n_trials
    assert rate <= 0.08, f"Type-I error {rate:.3f} exceeded finite-sample tolerance"


def test_hand_built_continuous_without_per_item_falls_back_to_sign_test():
    """Hand-built non-binary PairedResult without per_item rows falls back to
    exact McNemar sign test, never an asymptotic z-test."""
    res = PairedResult(n=20, wins=15, losses=5, diff=0.25, diff_se=0.05, per_item=[], binary=False)
    assert not res.decides_by_sign_flip
    assert res.decides_by_sign_test
    assert res.p == pytest.approx(0.04138946533203125)


def test_episode_cache_concurrent_lock_and_merge(tmp_path: Path):
    """Two EpisodeCache instances saving to the same file merge episodes,
    metadata, and generated batches instead of clobbering each other."""
    cache_path = tmp_path / "episodes.json"
    c1 = EpisodeCache(cache_path)
    c2 = EpisodeCache(cache_path)

    k_shared = c1.key("agent", "t0", {"v": 1})
    k_only_1 = c1.key("agent", "t1", {"v": 1})
    k_only_2 = c2.key("agent", "t2", {"v": 2})

    c1.append(k_shared, 0.8, meta={"cost_usd": 0.01})
    c1.append(k_only_1, 1.0, meta={"cost_usd": 0.02})
    c1.generated["batch_1"] = [{"id": "g1"}]
    c1.save()

    # c2 loaded before c1 saved; c2 adds disjoint keys + extends k_shared to 2 slots
    c2.append(k_shared, 0.8, meta={"cost_usd": 0.01})
    c2.append(k_shared, 0.9, meta={"cost_usd": 0.015})
    c2.append(k_only_2, 0.5, meta={"cost_usd": 0.03})
    c2.generated["batch_2"] = [{"id": "g2"}]
    c2.save()

    reloaded = EpisodeCache(cache_path)
    assert reloaded._data[k_only_1] == [1.0]
    assert reloaded._data[k_only_2] == [0.5]
    assert reloaded._data[k_shared] == [0.8, 0.9]
    assert reloaded.get_meta(k_only_1, 0) == {"cost_usd": 0.02}
    assert reloaded.get_meta(k_only_2, 0) == {"cost_usd": 0.03}
    assert reloaded.get_meta(k_shared, 1) == {"cost_usd": 0.015}
    assert "batch_1" in reloaded.generated and "batch_2" in reloaded.generated


def test_episode_cache_does_not_mix_score_and_meta_on_conflicting_slot(tmp_path: Path):
    """When job 1 saves score 0.9 with no telemetry and job 2 saves score 0.2
    with cost $0.01 for the same slot, slot 0 must retain (0.9, {}) and only
    newly appended slots take job 2's telemetry (Devin Review regression)."""
    cache_path = tmp_path / "episodes.json"
    c1 = EpisodeCache(cache_path)
    c2 = EpisodeCache(cache_path)
    k = c1.key("agent", "t0", {"v": 1})

    c1.append(k, 0.9)  # no metadata
    c1.save()

    c2.append(k, 0.2, meta={"cost_usd": 0.01})
    c2.append(k, 0.5, meta={"cost_usd": 0.02})
    c2.save()

    reloaded = EpisodeCache(cache_path)
    assert reloaded._data[k] == [0.9, 0.5]
    assert reloaded.get_meta(k, 0) == {}
    assert reloaded.get_meta(k, 1) == {"cost_usd": 0.02}


def test_episode_cache_loads_from_read_only_directory(tmp_path: Path):
    """Loading an existing EpisodeCache from a read-only directory must succeed
    without failing on sidecar .lock creation."""
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    cache_path = ro_dir / "episodes.json"
    c = EpisodeCache(cache_path)
    k = c.key("agent", "t0", {"v": 1})
    c.append(k, 0.75)
    c.save()
    (ro_dir / "episodes.json.lock").unlink(missing_ok=True)
    ro_dir.chmod(0o555)
    try:
        loaded = EpisodeCache(cache_path)
        assert loaded._data[k] == [0.75]
    finally:
        ro_dir.chmod(0o755)


def test_paired_power_rho_and_pilot_files(tmp_path: Path, capsys):
    """tasks_needed and `gateadapt power` support paired --rho and empirical pilot files."""
    n_ind = tasks_needed(effect=0.10, base=0.5, alpha=0.05, power=0.8, stat="z", rho=0.0)
    n_pos = tasks_needed(effect=0.10, base=0.5, alpha=0.05, power=0.8, stat="z", rho=0.6)
    n_neg = tasks_needed(effect=0.10, base=0.5, alpha=0.05, power=0.8, stat="z", rho=-0.4)
    assert n_pos < n_ind < n_neg

    s_ind = tasks_needed(effect=0.10, base=0.5, alpha=0.05, power=0.8, stat="sign", rho=0.0)
    s_pos = tasks_needed(effect=0.10, base=0.5, alpha=0.05, power=0.8, stat="sign", rho=0.6)
    assert s_pos < s_ind

    # Fréchet-Hoeffding feasibility clamping: base=0.7, effect=0.2 -> p_m=0.9,
    # minimum feasible p_disc = 0.2, min variance = 0.2 - 0.04 = 0.16 -> 32 tasks (not 5!)
    assert tasks_needed(effect=0.2, base=0.7, alpha=0.05, power=0.8, stat="z", rho=1.0) == 32
    assert tasks_needed(effect=0.2, base=0.7, alpha=0.05, power=0.8, stat="z", rho=-1.0) >= 32

    # CLI --rho works and rejects out-of-range rho
    assert main(["power", "--effect", "0.10", "--base", "0.5", "--rho", "0.6"]) == 0
    out = capsys.readouterr().out
    assert "ρ 0.6" in out
    assert f"paired tasks needed: {n_pos}" in out

    assert main(["power", "--effect", "0.10", "--rho", "1.5"]) == 2
    capsys.readouterr()

    # CLI --baseline + --candidate pilot empirical diff_sd
    base_f = tmp_path / "base.jsonl"
    cand_f = tmp_path / "cand.jsonl"
    base_f.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "score": 0.5}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    cand_f.write_text(
        "\n".join(
            json.dumps({"id": f"t{i}", "score": 0.7 if i % 2 == 0 else 0.4})
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["power", "--effect", "0.10", "--baseline", str(base_f), "--candidate", str(cand_f)]) == 0
    out_pilot = capsys.readouterr().out
    assert "pilot diff_sd" in out_pilot and "10 paired tasks" in out_pilot

    # Missing partner file exits 2
    assert main(["power", "--effect", "0.10", "--baseline", str(base_f)]) == 2
    capsys.readouterr()

    # Zero-variance pilot (identical zero diffs AND identical nonzero float diffs) exits 2
    assert main(["power", "--effect", "0.10", "--baseline", str(base_f), "--candidate", str(base_f)]) == 2
    capsys.readouterr()

    const_b = tmp_path / "const_b.jsonl"
    const_c = tmp_path / "const_c.jsonl"
    const_b.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 0.0}) for i in range(10)) + "\n", encoding="utf-8")
    const_c.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 0.1}) for i in range(10)) + "\n", encoding="utf-8")
    assert main(["power", "--effect", "0.10", "--baseline", str(const_b), "--candidate", str(const_c)]) == 2
    capsys.readouterr()
