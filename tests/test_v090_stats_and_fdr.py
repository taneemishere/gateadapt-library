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
    """Gate(multiplicity='saffron') persists fdr_step events across processes and rolls back on AgentError."""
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

    g1 = Gate(run=run, dev=tasks, ledger_path=str(ledger), alpha=0.05, multiplicity="saffron")
    # Bad PR: rejected, recorded as non-discovery
    d_bad = g1.admit({"mode": "base"}, Mutation(id="m_bad", kind="prompt_patch", patch={"mode": "bad"}, family="f1"))
    assert d_bad.verdict == Verdict.REJECT
    assert d_bad.detail["multiplicity"] == "saffron"

    # Crashed PR: rolls back without writing fdr_step
    with pytest.raises(AgentError):
        g1.admit({"mode": "base"}, Mutation(id="m_boom", kind="prompt_patch", patch={"mode": "boom"}, family="f1"))
    fdr_events = [e for e in read_ledger(ledger) if e.get("event") == "fdr_step"]
    assert len(fdr_events) == 1

    # Fresh process reloads SAFFRON state from ledger and commits a strong PR
    g2 = Gate(run=run, dev=tasks, ledger_path=str(ledger), alpha=0.05, multiplicity="saffron")
    d_good = g2.admit({"mode": "base"}, Mutation(id="m_good", kind="prompt_patch", patch={"mode": "good"}, family="f1"))
    assert d_good.verdict == Verdict.COMMIT
    assert d_good.detail["fdr_hat"] <= 0.05
    fdr_events_2 = [e for e in read_ledger(ledger) if e.get("event") == "fdr_step"]
    assert len(fdr_events_2) == 2
    assert fdr_events_2[-1]["discovered"] is True


def test_devin_review_fixes_addis_synthesis_and_discrete_binary_calibration(tmp_path: Path):
    """Regressions for Devin Review #1 & #4: Gate rejects ADDIS and cumulative synthesis with SAFFRON;
    11-pair discrete binary sign-test null stream through Gate(SAFFRON) stays calibrated."""
    tasks = [Task(id=f"t{i}", tags={}, data={}) for i in range(11)]
    reserve = [Task(id=f"r{i}", tags={}, data={}) for i in range(11)]

    with pytest.raises(InputError, match="addis"):
        Gate(run=lambda t, c: 0.0, dev=tasks, multiplicity="addis")

    with pytest.raises(InputError, match="synthesis"):
        Gate(run=lambda t, c: 0.0, dev=tasks, reserve=reserve, multiplicity="saffron")

    with pytest.raises(InputError, match="synthesis"):
        Gate(run=lambda t, c: 0.0, dev=tasks, generate=lambda fn, n, rng: [], multiplicity="saffron")

    # 11 fair binary discordances per comparison through actual Gate(multiplicity='saffron')
    rng = random.Random(2026)
    false_commits = 0
    n_streams = 80
    for s in range(n_streams):
        g = Gate(run=lambda t, c: 0.0, dev=tasks, alpha=0.05, min_n=8, multiplicity="saffron")
        committed_any = False
        for k in range(25):
            mid = f"s{s}_m{k}"
            flips = [1 if rng.random() < 0.5 else 0 for _ in range(11)]
            g.surface.run = (
                lambda _flips=flips: lambda t, c: (
                    (0.0 if c.get("mid") is None else 1.0)
                    if _flips[int(t.id[1:])]
                    else (1.0 if c.get("mid") is None else 0.0)
                )
            )()
            d = g.admit({}, Mutation(id=mid, kind="prompt_patch", patch={"mid": mid}, family="bin11"))
            if d.verdict in (Verdict.COMMIT, Verdict.SCOPE_CORRECT):
                committed_any = True
        if committed_any:
            false_commits += 1
    assert false_commits / n_streams <= 0.05


def test_devin_review_writable_ledger_concurrent_fdr_revalidation(tmp_path: Path):
    """Regression for Devin Review #2: overlapping writable-ledger SAFFRON admissions cannot
    publish a stale commit after another admission lowers alpha_t below its p-value."""
    ledger = tmp_path / "ledger.jsonl"
    tasks = [Task(id=f"t{i}", tags={}, data={}) for i in range(20)]

    # Admission B measures 10 wins, 0 losses (p = 0.001953 < alpha_1 = 0.00547).
    # While B is mid-measurement, Admission A finishes a non-candidate (12 wins, 8 losses,
    # p = 0.5034 > lam = 0.5), lowering alpha_2 to 0.00180 < 0.001953.
    injected = {"done": False}

    def run_a(t: Task, cfg: dict) -> float:
        i = int(t.id[1:])
        base = 0.0 if i < 12 else 1.0
        if cfg.get("cand"):
            return 1.0 if i < 12 else 0.0
        return base

    def run_b(t: Task, cfg: dict) -> float:
        if not injected["done"]:
            injected["done"] = True
            ga = Gate(run=run_a, dev=tasks, ledger_path=str(ledger), alpha=0.05, multiplicity="saffron")
            da = ga.admit({}, Mutation(id="pr-a", kind="prompt_patch", patch={"cand": True}, family="fam"))
            assert da.verdict == Verdict.ABSTAIN_WITH_RECORD
        i = int(t.id[1:])
        base = 0.0 if i < 12 else 1.0
        if cfg.get("cand"):
            return 1.0 if i < 10 else base
        return base

    gb = Gate(run=run_b, dev=tasks, ledger_path=str(ledger), alpha=0.05, multiplicity="saffron")
    db = gb.admit({}, Mutation(id="pr-b", kind="prompt_patch", patch={"cand": True}, family="fam"))
    assert db.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert db.detail["reason"] == "fdr_level_changed"
    assert not any(m.id == "pr-b" for m in gb.committed)
    # Publication-time FDR refusal must NOT be queued for deferred promotion (in-memory or on reload)
    assert not any(m.id == "pr-b" for m, _ in gb.deferred)
    gc = Gate(run=run_b, dev=tasks, ledger_path=str(ledger), alpha=0.05, multiplicity="saffron")
    assert not any(m.id == "pr-b" for m, _ in gc.deferred)


def test_devin_review_stale_scope_correct_and_target_alpha_mismatch(tmp_path: Path):
    """Regressions for Devin Review #3 & #5: stale scope_correct fragments are refused when
    alpha_t drops, and mid-stream --alpha changes fail closed in Gate and merge_fragments."""
    ledger = tmp_path / "ledger.jsonl"
    tasks = [
        Task(id=f"a{i}", tags={"grp": "A"}, data={}) for i in range(11)
    ] + [
        Task(id=f"b{i}", tags={"grp": "B"}, data={}) for i in range(11)
    ]

    # Fragment 1: homogeneous non-candidate (6 wins, 5 losses in A; 6 wins, 5 losses in B -> p = 0.83 > 0.5)
    def run_noop(t: Task, cfg: dict) -> float:
        idx = int(t.id[1:])
        win = idx < 6
        if cfg.get("cand"):
            return 1.0 if win else 0.0
        return 0.0 if win else 1.0

    g1 = Gate(run=run_noop, dev=tasks, ledger_path=str(ledger), ledger_read_only=True, alpha=0.05, multiplicity="saffron")
    d1 = g1.admit({}, Mutation(id="pr1-noop", kind="prompt_patch", patch={"cand": True}, family="fam"))
    assert d1.verdict == Verdict.ABSTAIN_WITH_RECORD
    p1 = write_fragment(tmp_path / "f1.json", {**g1.last_fragment, "pr_number": 201})

    # Fragment 2: 11 wins in A, 11 losses in B -> SCOPE_CORRECT at alpha_1 = 0.00547 (subgroup p = 0.000977)
    def run_sc(t: Task, cfg: dict) -> float:
        if t.tags["grp"] == "A":
            return 1.0 if cfg.get("cand") else 0.0
        return 0.0 if cfg.get("cand") else 1.0

    g2 = Gate(run=run_sc, dev=tasks, ledger_path=str(ledger), ledger_read_only=True, alpha=0.05, multiplicity="saffron")
    d2 = g2.admit({}, Mutation(id="pr2-sc", kind="prompt_patch", patch={"cand": True}, family="fam"))
    assert d2.verdict == Verdict.SCOPE_CORRECT
    p2 = write_fragment(tmp_path / "f2.json", {**g2.last_fragment, "pr_number": 202})

    # Merge PR 201 then PR 202: PR 202 must be REFUSED because alpha dropped from 0.00547 to 0.00180
    res = merge_fragments(ledger, [p1, p2])
    assert len(res["merged"]) == 1
    assert len(res["refused"]) == 1
    assert res["refused"][0]["reason"] == "fdr_level_changed"
    assert res["refused"][0]["scope_corrected"] is True

    # Finding #5: changing --alpha from 0.05 to 0.10 on the SAME family fails closed in Gate AND merge_fragments,
    # while an UNRELATED new family at 0.10 is not blocked by 'fam's history at 0.05.
    g_same = Gate(run=run_noop, dev=tasks, ledger_path=str(ledger), alpha=0.10, multiplicity="saffron")
    with pytest.raises(InputError, match="target alpha"):
        g_same.admit({}, Mutation(id="pr3-same-fam", kind="prompt_patch", patch={"cand": True}, family="fam"))

    d_other = g_same.admit(
        {}, Mutation(id="pr3-new-fam", kind="prompt_patch", patch={"cand": True}, family="retrieval")
    )
    assert d_other.verdict == Verdict.ABSTAIN_WITH_RECORD

    g3 = Gate(run=run_noop, dev=tasks, alpha=0.10, multiplicity="saffron", ledger_read_only=True)
    g3.admit({}, Mutation(id="pr3-wrong-alpha", kind="prompt_patch", patch={"cand": True}, family="fam"))
    p3 = write_fragment(tmp_path / "f3.json", {**g3.last_fragment, "pr_number": 203})
    res3 = merge_fragments(ledger, [p3])
    assert len(res3["refused"]) == 1
    assert res3["refused"][0]["reason"] == "fdr_target_mismatch"

    # Sequence preflight: [new_family, conflicting_family] at alpha=0.10 must exit 2
    # with ZERO writes to the ledger (no partial write for the first mutation).
    before_count = len(read_ledger(ledger))
    cfg_p = tmp_path / "cfg.json"
    cfg_p.write_text("{}\n", encoding="utf-8")
    tasks_p = tmp_path / "tasks.jsonl"
    tasks_p.write_text(
        "\n".join(json.dumps({"id": t.id, "tags": t.tags, "data": {}}) for t in tasks) + "\n",
        encoding="utf-8",
    )
    agent_p = tmp_path / "agent.py"
    agent_p.write_text("def run(t, c):\n    return 0.5\n", encoding="utf-8")
    m_new = tmp_path / "m_new.json"
    m_new.write_text(
        json.dumps({"id": "m-new", "kind": "prompt_patch", "patch": {"x": 1}, "family": "brand-new"}) + "\n",
        encoding="utf-8",
    )
    m_bad = tmp_path / "m_bad.json"
    m_bad.write_text(
        json.dumps({"id": "m-bad", "kind": "prompt_patch", "patch": {"x": 2}, "family": "fam"}) + "\n",
        encoding="utf-8",
    )
    rc_seq = main(
        [
            "sequence",
            str(m_new),
            str(m_bad),
            "--config",
            str(cfg_p),
            "--tasks",
            str(tasks_p),
            "--run",
            f"{agent_p}:run",
            "--ledger",
            str(ledger),
            "--multiplicity",
            "saffron",
            "--alpha",
            "0.10",
            "--json",
        ]
    )
    assert rc_seq == 2
    assert len(read_ledger(ledger)) == before_count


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


def test_concurrent_new_saffron_family_alpha_race_rolls_back_in_memory_commit(tmp_path: Path):
    """If a concurrent writer creates the same new SAFFRON family at a different alpha
    while our Gate is measuring, InputError must roll back our in-memory commit."""
    ledger = tmp_path / "ledger.jsonl"
    tasks = [Task(id=f"t{i}", tags={}, data={}) for i in range(16)]
    mut_a = Mutation(id="m_a", kind="prompt_patch", family="race_fam", patch={"v": 1})
    mut_b = Mutation(id="m_b", kind="prompt_patch", family="race_fam", patch={"v": 2})

    def run_g1(task: Task, cfg: dict) -> float:
        return 1.0 if cfg.get("v") else 0.0

    g1 = Gate(run=run_g1, dev=tasks, alpha=0.05, multiplicity="saffron", ledger_path=str(ledger))

    raced = {"done": False}

    def run_g2(task: Task, cfg: dict) -> float:
        # Simulate g1 racing in and creating race_fam at alpha=0.05 while g2 is measuring.
        if not raced["done"]:
            raced["done"] = True
            d1 = g1.admit({"v": 0}, mut_a)
            assert d1.verdict == Verdict.COMMIT
        return 1.0 if cfg.get("v") else 0.0

    g2 = Gate(run=run_g2, dev=tasks, alpha=0.10, multiplicity="saffron", ledger_path=str(ledger))

    # g2 started before race_fam existed, measured a COMMIT, then hit InputError under ledger_lock.
    # Its in-memory committed set and policies must be rolled back cleanly.
    with pytest.raises(InputError, match="target alpha"):
        g2.admit({"v": 0}, mut_b)
    assert raced["done"] is True
    assert g2.committed == []
    assert "m_b" not in g2._artifact_policies
    assert "race_fam" not in g2._pools

