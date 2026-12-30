"""Tests for v0.9.0: Waudby-Smith & Ramdas betting NI bounds and true online FDR (SAFFRON / ADDIS)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from gateadapt import (
    ADDIS,
    SAFFRON,
    Gate,
    Mutation,
    OnlineFDRPool,
    PairedResult,
    Task,
    Verdict,
    compare_runs,
    eval_pair,
    eval_pair_trials,
    inferiority_p,
    merge_fragments,
    non_inferiority_needed,
    non_inferiority_p,
    read_ledger,
    write_fragment,
)
from gateadapt.cli import main
from gateadapt.errors import AgentError, InputError

# ---------------------------------------------------------------------------
# 1. Waudby-Smith & Ramdas (2024) diversified betting martingale NI bounds
# ---------------------------------------------------------------------------


def test_betting_ni_exact_ci_pvalue_duality_both_tails():
    """ci[0] > -margin iff non_inferiority_p < alpha/2, and ci[1] < -margin iff inferiority_p < alpha/2."""
    panels = [
        eval_pair_trials(list(range(24)), lambda i: ([1.0, 0.0, 0.0], [1.0, 1.0, 0.0] if i < 10 else [1.0, 0.0, 0.0])),
        eval_pair_trials(list(range(24)), lambda i: ([1.0, 1.0, 0.0], [0.0, 0.0, 0.0] if i < 12 else [1.0, 1.0, 0.0])),
        eval_pair_trials(list(range(24)), lambda _: ([1.0, 0.0, 1.0], [1.0, 0.0, 1.0])),
        eval_pair([Task(id=f"t{i}", tags={}, data={}) for i in range(30)], lambda t: (0.4, 0.4 + (0.05 if int(t.id[1:]) % 3 == 0 else -0.02))),
        eval_pair([Task(id="only", tags={}, data={})], lambda _: (0.2, 0.9)),
    ]
    for m in panels:
        for alpha in (0.01, 0.05, 0.10):
            lo, hi = m.non_inferiority_ci(level=1.0 - alpha)
            assert -1.0 <= lo <= m.diff <= hi <= 1.0
            for margin in (0.01, 0.03, 0.05, 0.10, 0.25, 0.50):
                p_ni = non_inferiority_p(m, margin)
                p_inf = inferiority_p(m, margin)
                if abs(lo - (-margin)) > 1e-9:
                    assert (lo > -margin) == (p_ni < alpha / 2.0)
                if abs(hi - (-margin)) > 1e-9:
                    assert (hi < -margin) == (p_inf < alpha / 2.0)


def test_betting_ni_permutation_invariance():
    """Shuffling task order produces bit-identical betting NI p-values and CIs."""
    rng = random.Random(7)
    diffs = [rng.choice([-1.0, -2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3, 1.0]) for _ in range(32)]
    m1 = eval_pair([Task(id=f"t{i}", tags={}, data={}) for i in range(32)], lambda t: (0.5, 0.5 + 0.5 * diffs[int(t.id[1:])]))
    order = list(range(32))
    rng.shuffle(order)
    m2 = eval_pair([Task(id=f"t{i}", tags={}, data={}) for i in order], lambda t: (0.5, 0.5 + 0.5 * diffs[int(t.id[1:])]))
    assert m1.non_inferiority_ci(0.95) == m2.non_inferiority_ci(0.95)
    assert non_inferiority_p(m1, 0.03) == non_inferiority_p(m2, 0.03)
    assert inferiority_p(m1, 0.03) == inferiority_p(m2, 0.03)


def test_betting_ni_certifies_moderate_panels_where_eb_abstained():
    """50 zero-diff multi-trial tasks at margin=0.10 certify NI under betting martingale (vs EB needing >200)."""
    m50 = eval_pair_trials(list(range(50)), lambda _: ([1.0, 0.0, 1.0], [1.0, 0.0, 1.0]))
    lo, hi = m50.non_inferiority_ci(0.95)
    assert lo > -0.10
    assert hi < 0.10
    assert non_inferiority_p(m50, 0.10) < 0.025
    assert non_inferiority_needed(m50, 0.10, alpha=0.05) == 0


def test_betting_ni_finite_sample_type1_calibration():
    """Monte Carlo verification of finite-sample Type-I error <= alpha/2 across adversarial null distributions."""
    rng = random.Random(2025)
    margin = 0.05
    delta = 0.025
    n_sim = 800
    n_tasks = 24

    # 1. Extreme two-point on {-1, +1} with E[D] = -margin
    p_plus = (1.0 - margin) / 2.0
    hits_2pt = 0
    for _ in range(n_sim):
        diffs = [1.0 if rng.random() < p_plus else -1.0 for _ in range(n_tasks)]
        m = PairedResult(n_tasks, 0, 0, sum(diffs) / n_tasks, 0.0, [{"id": str(i), "diff": d} for i, d in enumerate(diffs)], False)
        if non_inferiority_p(m, margin) < delta:
            hits_2pt += 1
    assert hits_2pt / n_sim <= delta

    # 2. 3-trial discrete differences with E[D] = -margin
    hits_3tr = 0
    for _ in range(n_sim):
        diffs = []
        for _ in range(n_tasks):
            b = sum(1.0 for _ in range(3) if rng.random() < 0.55) / 3.0
            c = sum(1.0 for _ in range(3) if rng.random() < 0.55 - margin) / 3.0
            diffs.append(c - b)
        m = PairedResult(n_tasks, 0, 0, sum(diffs) / n_tasks, 0.0, [{"id": str(i), "diff": d} for i, d in enumerate(diffs)], False)
        if non_inferiority_p(m, margin) < delta:
            hits_3tr += 1
    assert hits_3tr / n_sim <= delta


def test_betting_ni_fallback_without_per_item():
    """Hand-built PairedResult with empty per_item falls back cleanly to empirical Bernstein."""
    m = PairedResult(n=50, wins=0, losses=0, diff=0.0, diff_se=0.0, per_item=[], binary=False)
    lo, hi = m.non_inferiority_ci(0.95)
    assert lo < -0.40
    assert hi > 0.40
    assert non_inferiority_p(m, 0.03) > 0.5


# ---------------------------------------------------------------------------
# 2. True Online FDR: SAFFRON (2018) & ADDIS (2019)
# ---------------------------------------------------------------------------


def test_online_fdr_validation():
    with pytest.raises(InputError):
        SAFFRON(alpha=0.0)
    with pytest.raises(InputError):
        SAFFRON(alpha=1.0)
    with pytest.raises(InputError):
        ADDIS(alpha=0.05, tau=0.3, lam=0.4)
    with pytest.raises(InputError):
        OnlineFDRPool(alpha=0.05, tau=1.0, lam=0.5, w0=0.025)  # w0 must be strictly < (tau-lam)*alpha


def test_saffron_and_addis_fdp_invariant_and_replenishment():
    """fdp_hat <= alpha holds identically at every step, and discoveries replenish alpha_t."""
    rng = random.Random(123)
    for pool in (SAFFRON(alpha=0.05), ADDIS(alpha=0.05)):
        for _ in range(250):
            # Mix of strong signals, uniform nulls, and conservative nulls
            r = rng.random()
            if r < 0.20:
                p = 1e-4
            elif r < 0.60:
                p = rng.random()
            else:
                p = 0.85
            pool.observe(p)
            assert pool.fdp_hat <= pool.alpha + 1e-12
            assert pool.peek_alpha() > 0.0
        assert pool.discoveries > 20  # never stalls permanently


def test_addis_discards_conservative_nulls_without_losing_alpha():
    """ADDIS discards p > tau (e.g. harmful PRs mapped to p=1.0) at zero wealth cost."""
    saf = SAFFRON(alpha=0.05)
    add = ADDIS(alpha=0.05, tau=0.5, lam=0.25)
    a_add_0 = add.peek_alpha()
    a_saf_0 = saf.peek_alpha()
    for _ in range(20):
        saf.observe(1.0)
        add.observe(1.0)
    # ADDIS discarded all 20 conservative nulls -> alpha_t unchanged!
    assert add.discarded == 20
    assert add.peek_alpha() == pytest.approx(a_add_0)
    # SAFFRON spent discount steps on all 20 -> alpha_t decayed sharply
    assert saf.peek_alpha() < a_saf_0 * 0.05


def test_online_fdr_monte_carlo_calibration():
    """Empirical online FDR across 300 independent 40-test streams stays <= target alpha = 0.05."""
    rng = random.Random(99)
    alpha = 0.05
    n_streams = 300
    n_steps = 40
    for make_pool in (lambda: SAFFRON(alpha=alpha), lambda: ADDIS(alpha=alpha)):
        fdp_sum = 0.0
        for _ in range(n_streams):
            pool = make_pool()
            false_disc = 0
            total_disc = 0
            for _ in range(n_steps):
                is_null = rng.random() < 0.75
                p = rng.random() if is_null else rng.random() ** 25
                _, disc = pool.observe(p)
                if disc:
                    total_disc += 1
                    if is_null:
                        false_disc += 1
            if total_disc > 0:
                fdp_sum += false_disc / total_disc
        empirical_fdr = fdp_sum / n_streams
        assert empirical_fdr <= alpha


def test_gate_online_fdr_persistence_and_rollback(tmp_path: Path):
    """Gate(multiplicity='addis') persists fdr_step events across processes and rolls back on AgentError."""
    ledger = tmp_path / "ledger.jsonl"
    tasks = [Task(id=f"t{i}", tags={}, data={}) for i in range(24)]

    def run(task: Task, cfg: dict) -> float:
        mode = cfg.get("mode", "base")
        if mode == "boom":
            raise RuntimeError("agent crashed")
        if mode == "good":
            return 1.0
        if mode == "bad":
            return 0.0
        return 0.5

    g1 = Gate(run=run, dev=tasks, ledger_path=str(ledger), alpha=0.05, multiplicity="addis")
    # Bad PR: rejected, ADDIS discards p=1.0 at zero wealth cost
    d_bad = g1.admit({"mode": "base"}, Mutation(id="m_bad", kind="prompt_patch", patch={"mode": "bad"}, family="f1"))
    assert d_bad.verdict == Verdict.REJECT
    assert d_bad.detail["multiplicity"] == "addis"

    # Crashed PR: rolls back without writing fdr_step
    with pytest.raises(AgentError):
        g1.admit({"mode": "base"}, Mutation(id="m_boom", kind="prompt_patch", patch={"mode": "boom"}, family="f1"))
    fdr_events = [e for e in read_ledger(ledger) if e.get("event") == "fdr_step"]
    assert len(fdr_events) == 1

    # Fresh process reloads ADDIS state from ledger and commits a strong PR
    g2 = Gate(run=run, dev=tasks, ledger_path=str(ledger), alpha=0.05, multiplicity="addis")
    d_good = g2.admit({"mode": "base"}, Mutation(id="m_good", kind="prompt_patch", patch={"mode": "good"}, family="f1"))
    assert d_good.verdict == Verdict.COMMIT
    assert d_good.detail["fdr_hat"] <= 0.05
    fdr_events_2 = [e for e in read_ledger(ledger) if e.get("event") == "fdr_step"]
    assert len(fdr_events_2) == 2
    assert fdr_events_2[-1]["discovered"] is True


def test_cross_pr_online_fdr_fragment_merge_refuses_stale_commit(tmp_path: Path, capsys):
    """Two concurrent PRs evaluated in read-only SAFFRON mode: if PR #1 drains alpha_t, PR #2's borderline commit is refused at merge."""
    ledger = tmp_path / "ledger.jsonl"
    base = tmp_path / "base.jsonl"
    cand_noop = tmp_path / "cand_noop.jsonl"
    cand_borderline = tmp_path / "cand_borderline.jsonl"

    # 20 binary tasks: noop has 12 wins, 8 losses (p = 0.5034 > lam=0.5 -> non-candidate, decays alpha_t!)
    base.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 0 if i < 12 else 1}) for i in range(20)) + "\n", encoding="utf-8")
    cand_noop.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 1 if i < 12 else 0}) for i in range(20)) + "\n", encoding="utf-8")
    # Borderline PR: 10 wins, 0 losses -> sign test p = 2 * 0.5^10 = 0.001953
    # At step 1 SAFFRON (alpha=0.05): alpha_1 = 0.0125 * 0.4375 = 0.00547 -> COMMIT (0.001953 < 0.00547)
    # After 1 non-candidate (noop): alpha_2 = 0.0125 * 0.4375 / 2^1.6 = 0.00180 -> 0.001953 > 0.00180 -> REFUSED!
    cand_borderline.write_text(
        "\n".join(
            json.dumps({"id": f"t{i}", "score": 1 if i < 10 else (0 if i < 12 else 1)})
            for i in range(20)
        )
        + "\n",
        encoding="utf-8",
    )

    f1_box: dict = {}
    d1 = compare_runs(
        base, cand_noop, artifact_id="pr1-noop", family="fam", alpha=0.05,
        multiplicity="saffron", ledger_path=ledger, ledger_read_only=True, fragment_out=f1_box,
    )
    assert d1.verdict == Verdict.ABSTAIN_WITH_RECORD
    p1 = write_fragment(tmp_path / "f1.json", {**f1_box, "pr_number": 101})

    f2_box: dict = {}
    d2 = compare_runs(
        base, cand_borderline, artifact_id="pr2-border", family="fam", alpha=0.05,
        multiplicity="saffron", ledger_path=ledger, ledger_read_only=True, fragment_out=f2_box,
    )
    assert d2.verdict == Verdict.COMMIT
    p2 = write_fragment(tmp_path / "f2.json", {**f2_box, "pr_number": 102})

    # Merge PR #101 first, then PR #102: PR #102 must be REFUSED because alpha_now dropped below its p!
    rc = main(["ledger", "merge", "--ledger", str(ledger), str(p1), str(p2)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "fdr_level_changed" in err

    res = merge_fragments(ledger, [p2])
    assert len(res["refused"]) == 1
    assert res["refused"][0]["reason"] == "fdr_level_changed"
