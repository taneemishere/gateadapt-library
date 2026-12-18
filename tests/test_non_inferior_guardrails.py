"""Tests for non-inferiority mode and guardrail metrics (cost, latency, zero-tolerance safety)."""

from __future__ import annotations

import json
import math
import random
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from gateadapt import (
    EvalScore,
    Gate,
    Guardrails,
    Mutation,
    Task,
    Verdict,
    compare_runs,
    eval_pair,
    format_junit,
    format_markdown,
    inferiority_p,
    load_eval_run,
    non_inferiority_needed,
    non_inferiority_p,
    read_ledger,
)
from gateadapt.cli import main
from gateadapt.errors import InputError

EX = Path(__file__).resolve().parent.parent / "examples"


def _panel(outcomes):
    items = [Task(id=str(i)) for i in range(len(outcomes))]
    return eval_pair(items, lambda it: outcomes[int(it.id)])


# ------------------------------------------------------- non-inferiority math


def test_non_inferiority_ci_and_p_agree_exactly():
    """Across binary (including wins==0 exact binomial) and continuous panels,
    the lower CI endpoint excludes -margin iff non_inferiority_p < alpha / 2,
    and the interval always contains its own point estimate."""
    alphas = (0.05, 0.025, 0.01)
    margins = (0.02, 0.05, 0.10)

    # Pure-loss/tie binary panels (wins == 0): exact Clopper-Pearson inversion
    for n in (24, 48, 100, 200):
        for losses in (0, 1, 2, 5, 10):
            res = _panel([(1.0, 0.0)] * losses + [(1.0, 1.0)] * (n - losses))
            for alpha in alphas:
                lo, hi = res.non_inferiority_ci(level=1 - alpha)
                assert lo <= res.diff <= hi
                for margin in margins:
                    p = non_inferiority_p(res, margin)
                    pi = inferiority_p(res, margin)
                    if abs(p - alpha / 2) > 1e-9:
                        assert (lo > -margin) == (p < alpha / 2), (n, losses, alpha, margin, lo, p)
                    if abs(pi - alpha / 2) > 1e-9:
                        assert (hi < -margin) == (pi < alpha / 2), (n, losses, alpha, margin, hi, pi)

    # General binary & continuous panels
    rng = random.Random(19)
    for _ in range(200):
        n = rng.choice((24, 60, 120))
        if rng.random() < 0.5:
            outcomes = [(float(rng.random() < 0.6), float(rng.random() < 0.6)) for _ in range(n)]
        else:
            outcomes = [(b := rng.random(), min(1.0, max(0.0, b + rng.uniform(-0.2, 0.2)))) for _ in range(n)]
        res = _panel(outcomes)
        for alpha in alphas:
            lo, hi = res.non_inferiority_ci(level=1 - alpha)
            assert lo <= res.diff <= hi
            for margin in margins:
                p = non_inferiority_p(res, margin)
                pi = inferiority_p(res, margin)
                if abs(p - alpha / 2) > 1e-9:
                    assert (lo > -margin) == (p < alpha / 2)
                if abs(pi - alpha / 2) > 1e-9:
                    assert (hi < -margin) == (pi < alpha / 2)


def test_non_inferiority_null_calibration():
    """Exact multinomial enumeration at the null boundary P(win) - P(loss) = -margin:
    false-commit probability stays strictly at or below nominal alpha/2 across
    small and large decks, including the exact reviewer worst-case points."""
    cases = [
        (8, 0.02, 0.05, [0.0, 0.1, 0.3, 0.4, 0.49]),
        (8, 0.02, 0.025, [0.0, 0.2, 0.4, 0.4459, 0.49]),
        (48, 0.02, 0.05, [0.0, 0.05, 0.2, 0.4, 0.49]),
        (48, 0.02, 0.025, [0.0, 0.05, 0.2, 0.445, 0.49]),
        (240, 0.05, 0.05, [0.0, 0.02, 0.1, 0.3, 0.475]),
    ]
    for n, margin, alpha, pw_list in cases:
        nom = alpha / 2.0
        rej = []
        for w in range(n + 1):
            for l_cnt in range(n - w + 1):
                if non_inferiority_p(
                    eval_pair([], lambda x: (0.0, 0.0))
                    if n == 0
                    else _binary_result(w, l_cnt, n),
                    margin,
                ) < nom:
                    rej.append((w, l_cnt))
        lg_n = math.lgamma(n + 1)
        for pw in pw_list:
            pl = pw + margin
            pt = max(0.0, 1.0 - pw - pl)
            prob = 0.0
            for w, l_cnt in rej:
                t = n - w - l_cnt
                if (w > 0 and pw == 0) or (l_cnt > 0 and pl == 0) or (t > 0 and pt == 0):
                    continue
                lp = lg_n - math.lgamma(w + 1) - math.lgamma(l_cnt + 1) - math.lgamma(t + 1)
                if w > 0:
                    lp += w * math.log(pw)
                if l_cnt > 0:
                    lp += l_cnt * math.log(pl)
                if t > 0:
                    lp += t * math.log(pt)
                prob += math.exp(lp)
            assert prob <= nom + 1e-9, (n, margin, alpha, pw, prob, nom)


def _binary_result(w: int, l_cnt: int, n: int):
    from gateadapt.stats import PairedResult

    diff = (w - l_cnt) / n
    var = ((w + l_cnt) - n * diff * diff) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(max(var, 0.0) / n) if n > 1 else 0.0
    return PairedResult(n=n, wins=w, losses=l_cnt, diff=diff, diff_se=se, per_item=[], binary=True)


def test_non_inferiority_verdicts_and_cheaper_model_swap():
    """Identical 100% model swap: superiority abstains, non-inferiority commits
    once the deck is large enough to rule out -margin, and abstains honestly on
    too-small decks with a real item-count hint."""
    base_200 = {f"t{i}": {"score": 1.0, "cost_usd": 0.020, "latency_ms": 800.0} for i in range(200)}
    cand_200 = {f"t{i}": {"score": 1.0, "cost_usd": 0.002, "latency_ms": 250.0} for i in range(200)}

    # Superiority mode abstains on identical accuracy
    d_sup = compare_runs(base_200, cand_200, mode="superiority")
    assert d_sup.verdict == Verdict.ABSTAIN_WITH_RECORD

    # Non-inferiority commits at margin=0.02 and reports cost/latency savings
    d_ni = compare_runs(
        base_200,
        cand_200,
        mode="non-inferior",
        margin=0.02,
        guardrails=Guardrails(max_cost_usd=0.005, max_p95_latency_ms=400.0),
    )
    assert d_ni.verdict == Verdict.COMMIT
    assert d_ni.detail["mode"] == "non_inferior"
    assert d_ni.detail["ci"][0] > -0.02
    assert d_ni.detail["guardrails"]["passed"] is True
    assert d_ni.detail["guardrails"]["metrics"]["cost_usd"]["pct_change"] == pytest.approx(-90.0)

    # Too small for 2% margin: 48 identical tasks must abstain honestly
    base_48 = {f"t{i}": 1.0 for i in range(48)}
    cand_48 = {f"t{i}": 1.0 for i in range(48)}
    d_small = compare_runs(base_48, cand_48, mode="non_inferior", margin=0.02)
    assert d_small.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d_small.detail["needed"]["need"] > 100  # needs ~183 total for 0-loss 2% margin
    assert non_inferiority_needed(_panel([(1.0, 1.0)] * 48), 0.02, 0.05) == d_small.detail["needed"]["need"]

    # Real regression exceeding margin rejects
    cand_reg = {f"t{i}": (0.0 if i < 20 else 1.0) for i in range(100)}
    d_reg = compare_runs({f"t{i}": 1.0 for i in range(100)}, cand_reg, mode="non_inferior", margin=0.05)
    assert d_reg.verdict == Verdict.REJECT


def test_non_inferiority_synthesis_and_transfer_probe():
    """Reserve synthesis resolves an underpowered non-inferiority check, and
    transfer probe passes on 0.0 diff while rejecting real probe regression."""
    dev_b = {f"d{i}": 1.0 for i in range(48)}
    dev_c = {f"d{i}": 1.0 for i in range(48)}
    # At margin 0.05 and quarter-look alpha 0.025 (one-sided 0.0125), 0 losses
    # needs ceil(log(0.0125)/log(0.95)) = 86 fresh items in the test pool.
    res_b = {f"r{i}": 1.0 for i in range(200)}
    res_c = {f"r{i}": 1.0 for i in range(200)}
    probe_ok_b = {f"p{i}": 1.0 for i in range(30)}
    probe_ok_c = {f"p{i}": 1.0 for i in range(30)}

    d = compare_runs(
        dev_b,
        dev_c,
        reserve_base=res_b,
        reserve_cand=res_c,
        probe_base=probe_ok_b,
        probe_cand=probe_ok_c,
        items_per_round=100,
        mode="non_inferior",
        margin=0.05,
    )
    assert d.verdict == Verdict.COMMIT
    assert d.detail["decided_by"] == "synthesis_pool"

    # Probe with a real -0.40 regression catches it as harm
    probe_bad_c = {f"p{i}": (0.0 if i < 12 else 1.0) for i in range(30)}
    d_bad = compare_runs(
        {f"d{i}": 1.0 for i in range(100)},
        {f"d{i}": 1.0 for i in range(100)},
        probe_base=probe_ok_b,
        probe_cand=probe_bad_c,
        mode="non_inferior",
        margin=0.05,
    )
    assert d_bad.verdict == Verdict.REJECT
    assert d_bad.detail["caught_by"] == "transfer_probe"
    assert d_bad.detail["probe"]["reason"] == "harm"


def test_non_inferiority_validation():
    with pytest.raises(InputError, match="unknown mode"):
        Gate(run=lambda t, c: 0.5, dev=[Task(id="t0")], mode="bogus")
    with pytest.raises(InputError, match="margin"):
        Gate(run=lambda t, c: 0.5, dev=[Task(id="t0")], mode="non_inferior", margin=0.0)
    with pytest.raises(InputError, match="margin"):
        Gate(run=lambda t, c: 0.5, dev=[Task(id="t0")], mode="non_inferior", margin=1.0)
    with pytest.raises(InputError, match="margin"):
        Gate(run=lambda t, c: 0.5, dev=[Task(id="t0")], mode="non_inferior", margin="not-a-number")  # type: ignore[arg-type]


def test_non_inferiority_reject_requires_evidence_beyond_margin():
    """16 losses on 300 perfect-baseline tasks at margin 0.05 has CI straddling
    -0.05 and must ABSTAIN rather than REJECT using the zero-difference p-value."""
    base = {f"t{i}": 1.0 for i in range(300)}
    cand = {f"t{i}": (0.0 if i < 16 else 1.0) for i in range(300)}
    d = compare_runs(base, cand, mode="non_inferior", margin=0.05)
    assert d.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d.detail["ci"][0] < -0.05 < d.detail["ci"][1]


# ------------------------------------------------------- guardrails


def test_guardrails_cost_latency_and_zero_tolerance():
    """Even a huge accuracy gain (+0.50) rejects on cost, latency, or safety breach."""
    base = {f"t{i}": {"score": 0.0, "cost_usd": 0.010, "latency_ms": 200.0} for i in range(20)}

    # 1. Absolute cost breach
    cand_costly = {f"t{i}": {"score": 1.0, "cost_usd": 0.050, "latency_ms": 200.0} for i in range(20)}
    d = compare_runs(base, cand_costly, guardrails=Guardrails(max_cost_usd=0.020))
    assert d.verdict == Verdict.REJECT and d.detail["caught_by"] == "guardrails"
    assert d.detail["guardrails"]["breaches"][0]["rule"] == "max_cost_usd"

    # 2. Paired relative cost increase breach (+50% vs +20% limit)
    cand_rel = {f"t{i}": {"score": 1.0, "cost_usd": 0.015, "latency_ms": 200.0} for i in range(20)}
    d_rel = compare_runs(base, cand_rel, guardrails=Guardrails(max_cost_increase_pct=20.0))
    assert d_rel.verdict == Verdict.REJECT
    assert d_rel.detail["guardrails"]["breaches"][0]["rule"] == "max_cost_increase_pct"

    # 3. p95 tail latency breach (18 tasks fast at 150ms, 2 tasks slow at 2500ms -> p95=2500ms)
    cand_tail = {
        f"t{i}": {"score": 1.0, "cost_usd": 0.010, "latency_ms": 2500.0 if i >= 18 else 150.0}
        for i in range(20)
    }
    d_lat = compare_runs(base, cand_tail, guardrails=Guardrails(max_p95_latency_ms=1000.0))
    assert d_lat.verdict == Verdict.REJECT
    assert d_lat.detail["guardrails"]["breaches"][0]["rule"] == "max_p95_latency_ms"

    d_lat_rel = compare_runs(base, cand_tail, guardrails=Guardrails(max_latency_increase_pct=50.0))
    assert d_lat_rel.verdict == Verdict.REJECT
    assert d_lat_rel.detail["guardrails"]["breaches"][0]["rule"] == "max_latency_increase_pct"

    # 4. Zero-tolerance safety breach on a single task rejects even with 100% accuracy
    cand_leak = {
        f"t{i}": {"score": 1.0, "violations": ["pii_leak"] if i == 7 else []}
        for i in range(20)
    }
    d_zt = compare_runs(base, cand_leak, guardrails=Guardrails(zero_tolerance=("pii_leak",)))
    assert d_zt.verdict == Verdict.REJECT and d_zt.detail["caught_by"] == "guardrails"
    assert d_zt.detail["guardrails"]["breaches"][0]["tasks"] == ["t7"]

    # Unrelated violation does not trip specific rule, but '*' catches any violation
    d_other = compare_runs(base, cand_leak, guardrails=Guardrails(zero_tolerance=("sql_injection",)))
    assert d_other.verdict == Verdict.COMMIT
    d_any = compare_runs(base, cand_leak, guardrails=Guardrails(zero_tolerance=("*",)))
    assert d_any.verdict == Verdict.REJECT

    # Zero-tolerance also catches a leak appearing on fresh probe items
    probe_b = {f"p{i}": {"score": 0.0} for i in range(12)}
    probe_c = {f"p{i}": {"score": 1.0, "violations": ["pii_leak"] if i == 3 else []} for i in range(12)}
    d_probe_leak = compare_runs(
        base,
        {f"t{i}": {"score": 1.0} for i in range(20)},
        probe_base=probe_b,
        probe_cand=probe_c,
        guardrails=Guardrails(zero_tolerance=("pii_leak",)),
    )
    assert d_probe_leak.verdict == Verdict.REJECT
    assert d_probe_leak.detail["probe"]["reason"] == "guardrail_violation"


def test_guardrail_refuses_missing_or_partial_telemetry_without_spending_alpha(tmp_path):
    """Any missing, NaN, or negative cost/latency on either arm (dev, probe, or
    reserve) raises InputError naming the task IDs and spends zero alpha."""
    base = {f"t{i}": 0.0 for i in range(20)}
    cand = {f"t{i}": 1.0 for i in range(20)}
    with pytest.raises(InputError, match="cost_usd.*'t0'"):
        compare_runs(base, cand, guardrails=Guardrails(max_cost_usd=0.05))
    with pytest.raises(InputError, match="latency_ms.*'t0'"):
        compare_runs(base, cand, guardrails=Guardrails(max_p95_latency_ms=500.0))

    # Partial telemetry: 239 of 240 missing cost -> must error, never commit
    base_p = {f"t{i}": {"score": 1.0, "cost_usd": 0.01} for i in range(240)}
    cand_p = {
        f"t{i}": ({"score": 1.0, "cost_usd": 0.005} if i == 0 else {"score": 1.0})
        for i in range(240)
    }
    ledger = tmp_path / "ledger.jsonl"
    for _ in range(4):
        with pytest.raises(InputError, match="candidate missing valid cost_usd.*'t1'"):
            compare_runs(
                base_p,
                cand_p,
                mode="non_inferior",
                margin=0.05,
                family="fam",
                ledger_path=ledger,
                guardrails=Guardrails(max_cost_usd=0.05),
            )
    # Zero alpha spent across 4 invalid runs
    assert read_ledger(ledger) == []

    # NaN and negative values on EvalScore count as missing, naming the task ID
    base_ok = {f"t{i}": EvalScore(id=f"t{i}", score=1.0, cost_usd=0.01) for i in range(12)}
    cand_nan = {
        f"t{i}": EvalScore(id=f"t{i}", score=1.0, cost_usd=float("nan") if i == 5 else 0.005)
        for i in range(12)
    }
    with pytest.raises(InputError, match="'t5'"):
        compare_runs(base_ok, cand_nan, guardrails=Guardrails(max_cost_usd=0.05))

    cand_neg = {
        f"t{i}": EvalScore(id=f"t{i}", score=1.0, cost_usd=-0.01 if i == 3 else 0.005)
        for i in range(12)
    }
    with pytest.raises(InputError, match="'t3'"):
        compare_runs(base_ok, cand_neg, guardrails=Guardrails(max_cost_usd=0.05))

    # Missing telemetry on probe or reserve fails before measurement
    probe_b = {f"p{i}": {"score": 1.0, "cost_usd": 0.01} for i in range(10)}
    probe_c = {
        f"p{i}": ({"score": 1.0} if i == 7 else {"score": 1.0, "cost_usd": 0.01})
        for i in range(10)
    }
    with pytest.raises(InputError, match="probe.*'p7'"):
        compare_runs(
            base_ok,
            base_ok,
            probe_base=probe_b,
            probe_cand=probe_c,
            guardrails=Guardrails(max_cost_usd=0.05),
        )

    res_b = {f"r{i}": {"score": 1.0, "cost_usd": 0.01} for i in range(10)}
    res_c = {
        f"r{i}": ({"score": 1.0} if i == 4 else {"score": 1.0, "cost_usd": 0.01})
        for i in range(10)
    }
    with pytest.raises(InputError, match="reserve.*'r4'"):
        compare_runs(
            base_ok,
            base_ok,
            reserve_base=res_b,
            reserve_cand=res_c,
            guardrails=Guardrails(max_cost_usd=0.05),
        )

    # Live Gate.admit refunds alpha on missing-telemetry InputError
    live_ledger = tmp_path / "live.jsonl"
    live_gate = Gate(
        run=lambda t, c: 1.0,
        dev=[Task(id=f"t{i}") for i in range(12)],
        draws=1,
        ledger_path=str(live_ledger),
        guardrails=Guardrails(max_cost_usd=0.05),
    )
    mut = Mutation(id="m1", patch={"x": 1}, scope="all", family="f1")
    for _ in range(4):
        with pytest.raises(InputError, match="cost_usd"):
            live_gate.admit({}, mut)
    assert live_gate._pool(mut)._spent == pytest.approx(0.0)
    assert live_gate._pool(mut).allocate() > 0.0


def test_g3_conditional_promotion_enforces_guardrails():
    """A deferred mutation whose joint run with a partner leaks PII or blows
    the cost cap must NOT be promoted by G3."""
    dev = [Task(id=f"d{i}") for i in range(16)]
    probe = [Task(id=f"p{i}") for i in range(16)]

    def run(task, cfg):
        a = bool(cfg.get("first"))
        b = bool(cfg.get("partner"))
        if a and b:
            return {"score": 1.0, "cost_usd": 2.00, "violations": ["pii_leak"]}
        if b:
            return {"score": 0.75, "cost_usd": 0.01}
        if a:
            return {"score": 0.0, "cost_usd": 0.01}
        return {"score": 0.0, "cost_usd": 0.01}

    gate = Gate(
        run=run,
        dev=dev,
        probe=probe,
        draws=1,
        guardrails=Guardrails(max_cost_usd=0.10, zero_tolerance=("*",)),
    )
    m_first = Mutation(id="first", patch={"first": True}, scope="all")
    m_partner = Mutation(id="partner", patch={"partner": True}, scope="all")

    d1 = gate.admit({}, m_first)
    assert d1.verdict == Verdict.ABSTAIN_WITH_RECORD
    d2 = gate.admit({}, m_partner)
    assert d2.verdict == Verdict.COMMIT
    assert [m.id for m in gate.committed] == ["partner"]
    blocked = [ev for ev in d2.detail.get("lifecycle", []) if ev["event"] == "promotion_blocked"]
    assert blocked and blocked[0]["artifact_id"] == "first"


def test_scope_correct_and_probe_enforce_numerical_guardrails():
    """scope_correct must not narrow into an expensive subset, and fresh probe
    runs must enforce cost/latency caps and preserve full breach details."""
    # Pooled dev cost = (20*0.30 + 180*0.001)/200 = $0.0309 <= $0.05,
    # but the winning tagged subset (20 tasks) costs $0.30 each -> must NOT scope_correct
    tasks = [Task(id=f"t{i}", tags={"hot": i < 20}) for i in range(200)]
    base = {f"t{i}": {"score": 0.5, "cost_usd": 0.001} for i in range(200)}
    cand = {
        f"t{i}": {
            "score": 1.0 if i < 20 else 0.5,
            "cost_usd": 0.30 if i < 20 else 0.001,
        }
        for i in range(200)
    }
    d_sc = compare_runs(
        base, cand, tasks=tasks, guardrails=Guardrails(max_cost_usd=0.05)
    )
    assert d_sc.verdict != Verdict.SCOPE_CORRECT

    # Clean dev + expensive/slow probe -> REJECT with full probe breach details
    dev_b = {f"d{i}": {"score": 1.0, "cost_usd": 0.002, "latency_ms": 100.0} for i in range(200)}
    dev_c = {f"d{i}": {"score": 1.0, "cost_usd": 0.002, "latency_ms": 100.0} for i in range(200)}
    pr_b = {f"p{i}": {"score": 1.0, "cost_usd": 0.002, "latency_ms": 100.0} for i in range(20)}
    pr_c = {f"p{i}": {"score": 1.0, "cost_usd": 1.000, "latency_ms": 5000.0} for i in range(20)}
    d_pr = compare_runs(
        dev_b,
        dev_c,
        probe_base=pr_b,
        probe_cand=pr_c,
        mode="non_inferior",
        margin=0.02,
        guardrails=Guardrails(max_cost_usd=0.003, max_p95_latency_ms=300.0),
    )
    assert d_pr.verdict == Verdict.REJECT
    assert d_pr.detail["caught_by"] == "transfer_probe"
    assert d_pr.detail["probe"]["reason"] == "guardrail_violation"
    rules = {b["rule"] for b in d_pr.detail["probe"]["breaches"]}
    assert rules == {"max_cost_usd", "max_p95_latency_ms"}
    md = format_markdown(d_pr)
    assert "**probe guardrail breach**" in md
    xml_root = ET.fromstring(format_junit(d_pr))
    assert "probe guardrail breach" in xml_root.find(".//failure").attrib["message"]


def test_audit_uses_stored_ledger_policy_and_warns_on_legacy_fallback(tmp_path, capsys):
    """Audit judges each committed artifact by the admission policy stored in
    the ledger (NI commits stay kept while ci_lo >= -margin, revoke when
    ci_lo < -margin or a guardrail breaks). Legacy ledger entries without a
    stored policy fall back to Gate config with a stderr warning."""
    ledger = tmp_path / "ni_audit.jsonl"
    tasks = [Task(id=f"t{i}") for i in range(500)]
    loss_count = 10
    cost_now = 0.002

    def run(t, cfg):
        idx = int(t.id[1:])
        if cfg.get("swap"):
            return {"score": 0.0 if idx < loss_count else 1.0, "cost_usd": cost_now}
        return {"score": 1.0, "cost_usd": 0.010}

    mut = Mutation(id="swap", patch={"swap": True}, scope="all")
    g_admit = Gate(
        run=run,
        dev=tasks,
        draws=1,
        ledger_path=str(ledger),
        mode="non_inferior",
        margin=0.05,
        guardrails=Guardrails(max_cost_usd=0.01),
    )
    d = g_admit.admit({}, mut)
    assert d.verdict == Verdict.COMMIT

    # Reload with default superiority Gate: ledger's stored NI policy must win -> kept
    g_audit1 = Gate(run=run, dev=tasks, draws=1, ledger_path=str(ledger))
    a1 = g_audit1.audit({})
    assert a1[0].detail["status"] == "kept"
    assert a1[0].detail["mode"] == "non_inferior"
    assert "policy_fallback" not in a1[0].detail

    # Drift past NI margin (35 losses -> ci_lo < -0.05) -> revoked
    loss_count = 35
    g_audit2 = Gate(run=run, dev=tasks, draws=1, ledger_path=str(ledger))
    a2 = g_audit2.audit({})
    assert a2[0].detail["status"] == "revoked"
    assert not g_audit2.committed

    # Guardrail breach on audit revokes even when quality is fine
    ledger_gr = tmp_path / "gr_audit.jsonl"
    loss_count = 0
    cost_now = 0.002
    g_gr = Gate(
        run=run,
        dev=tasks[:50],
        draws=1,
        ledger_path=str(ledger_gr),
        mode="non_inferior",
        margin=0.10,
        guardrails=Guardrails(max_cost_usd=0.01),
    )
    assert g_gr.admit({}, mut).verdict == Verdict.COMMIT
    cost_now = 0.50
    g_gr_re = Gate(run=run, dev=tasks[:50], draws=1, ledger_path=str(ledger_gr))
    a_gr = g_gr_re.audit({})
    assert a_gr[0].detail["status"] == "revoked"
    assert a_gr[0].detail["caught_by"] == "guardrails"

    # Legacy ledger entry with no "policy" field falls back to Gate config with a warning
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(
        json.dumps(
            {
                "event": "verdict",
                "artifact": mut.to_dict(),
                "verdict": "commit",
                "detail": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loss_count = 10
    cost_now = 0.002
    g_leg = Gate(
        run=run,
        dev=tasks,
        draws=1,
        ledger_path=str(legacy),
        mode="non_inferior",
        margin=0.05,
    )
    a_leg = g_leg.audit({})
    assert a_leg[0].detail["status"] == "kept"
    assert a_leg[0].detail["policy_fallback"] is True
    assert "no stored admission policy" in capsys.readouterr().err


def test_ni_continuous_bounded_calibration_and_extreme_binary_margins():
    """Continuous all-tie panel at n=150, margin=0.02 must NOT commit (null
    counterexample P(all tie)=4.83% > 2.50%), and extreme binary margins
    (n=8, margin=0.50; n=12, alpha=0.025) stay at or below nominal alpha/2."""
    # Reviewer's exact continuous counterexample: 150 pairs of (0.5, 0.5)
    base = {f"t{i}": 0.5 for i in range(150)}
    cand = {f"t{i}": 0.5 for i in range(150)}
    d = compare_runs(base, cand, mode="non_inferior", margin=0.02)
    assert d.verdict == Verdict.ABSTAIN_WITH_RECORD

    # Exact CI/p-value agreement on continuous panels
    for pairs in (
        [(0.5, 0.5)] * 150,
        [(0.4, 0.6)] * 30 + [(0.5, 0.5)] * 70,
        [(0.8, 0.3)] * 20 + [(0.5, 0.5)] * 80,
    ):
        m = _panel(pairs)
        for alpha in (0.05, 0.025):
            lo, hi = m.non_inferiority_ci(level=1 - alpha)
            for margin in (0.01, 0.02, 0.05, 0.15, 0.30):
                p_ni = non_inferiority_p(m, margin)
                p_inf = inferiority_p(m, margin)
                assert (lo > -margin) == (p_ni < alpha / 2)
                assert (hi < -margin) == (p_inf < alpha / 2)

    # Reviewer's exact extreme-margin binary repros
    for n, margin, alpha, pw in (
        (8, 0.50, 0.05, 0.25),
        (12, 0.50, 0.025, 0.25),
    ):
        pl = pw + margin
        pt = max(0.0, 1.0 - pw - pl)
        lg_n = math.lgamma(n + 1)
        prob = 0.0
        for w in range(n + 1):
            for l_cnt in range(n - w + 1):
                t = n - w - l_cnt
                m = _panel([(0.0, 1.0)] * w + [(1.0, 0.0)] * l_cnt + [(1.0, 1.0)] * t)
                if m.non_inferiority_ci(level=1 - alpha)[0] > -margin:
                    if (w > 0 and pw == 0) or (l_cnt > 0 and pl == 0) or (t > 0 and pt == 0):
                        continue
                    lp = lg_n - math.lgamma(w + 1) - math.lgamma(l_cnt + 1) - math.lgamma(t + 1)
                    if w > 0:
                        lp += w * math.log(pw)
                    if l_cnt > 0:
                        lp += l_cnt * math.log(pl)
                    if t > 0:
                        lp += t * math.log(pt)
                    prob += math.exp(lp)
        assert prob <= alpha / 2 + 1e-9


def test_live_missing_and_negative_telemetry_spend_zero_alpha(tmp_path):
    """Missing live dev/synthesis telemetry and negative live telemetry must
    raise InputError (exit 2) with zero alpha spent and zero ledger events,
    even when refund_decided=False."""
    from gateadapt.ledger import read_ledger

    # 1. Missing dev telemetry with refund_decided=False
    led1 = tmp_path / "l1.jsonl"
    g1 = Gate(
        run=lambda t, c: 1.0,
        dev=[Task(id=f"t{i}") for i in range(12)],
        draws=1,
        ledger_path=str(led1),
        refund_decided=False,
        guardrails=Guardrails(max_cost_usd=0.05),
    )
    mut = Mutation(id="m1", patch={"x": 1}, scope="all", family="f1")
    with pytest.raises(InputError, match="cost_usd"):
        g1.admit({}, mut)
    assert g1._pool(mut)._spent == 0.0
    assert g1._pool(mut)._look_index == 0
    assert read_ledger(led1) == []

    # 2. Inconclusive dev + missing synthesis telemetry -> 0 alpha spent, empty ledger
    led2 = tmp_path / "l2.jsonl"
    dev2 = [Task(id=f"d{i}") for i in range(12)]
    res2 = [Task(id=f"r{i}") for i in range(24)]

    def run_missing_syn(t, c):
        if t.id.startswith("r"):
            return 1.0  # missing cost_usd on synthesis reserve
        return {"score": 1.0, "cost_usd": 0.01}

    g2 = Gate(
        run=run_missing_syn,
        dev=dev2,
        reserve=res2,
        draws=1,
        ledger_path=str(led2),
        guardrails=Guardrails(max_cost_usd=0.05),
    )
    with pytest.raises(InputError, match="cost_usd"):
        g2.admit({}, mut)
    assert g2._pool(mut)._spent == 0.0
    assert g2._pool(mut)._look_index == 0
    assert read_ledger(led2) == []

    # 3. Negative live telemetry raises InputError (not AgentError) with 0 alpha spent
    led3 = tmp_path / "l3.jsonl"
    g3 = Gate(
        run=lambda t, c: {"score": 1.0, "cost_usd": -0.5},
        dev=[Task(id=f"t{i}") for i in range(12)],
        draws=1,
        ledger_path=str(led3),
        guardrails=Guardrails(max_cost_usd=0.05),
    )
    with pytest.raises(InputError, match="cost_usd"):
        g3.admit({}, mut)
    assert g3._pool(mut)._spent == 0.0
    assert read_ledger(led3) == []


def test_g3_deferred_policy_persists_across_ledger_reopen(tmp_path):
    """Reopening a ledger without the original guardrails must still enforce
    the deferred artifact's stored policy during G3 promotion, and a missing
    joint-telemetry InputError must not ambiguously persist the partner."""
    from gateadapt.ledger import committed_from_ledger

    dev = [Task(id=f"d{i}") for i in range(16)]
    probe = [Task(id=f"p{i}") for i in range(16)]
    ledger = tmp_path / "g3.jsonl"

    def run_bad_joint(task, cfg):
        a = bool(cfg.get("first"))
        b = bool(cfg.get("partner"))
        if a and b:
            return {"score": 1.0, "cost_usd": 2.00, "violations": ["pii_leak"]}
        if b:
            return {"score": 0.75, "cost_usd": 0.01}
        return {"score": 0.0, "cost_usd": 0.01}

    m_first = Mutation(id="first", patch={"first": True}, scope="all")
    m_partner = Mutation(id="partner", patch={"partner": True}, scope="all")

    g1 = Gate(
        run=run_bad_joint,
        dev=dev,
        probe=probe,
        draws=1,
        ledger_path=str(ledger),
        guardrails=Guardrails(max_cost_usd=0.10, zero_tolerance=("pii_leak",)),
    )
    assert g1.admit({}, m_first).verdict == Verdict.ABSTAIN_WITH_RECORD

    # Reopen ledger with NO guardrails configured on the new Gate
    g2 = Gate(run=run_bad_joint, dev=dev, probe=probe, draws=1, ledger_path=str(ledger))
    d2 = g2.admit({}, m_partner)
    assert d2.verdict == Verdict.COMMIT
    assert [m.id for m in g2.committed] == ["partner"]
    blocked = [ev for ev in d2.detail.get("lifecycle", []) if ev["event"] == "promotion_blocked"]
    assert blocked and blocked[0]["artifact_id"] == "first"

    # Missing joint telemetry during promotion must NOT leave partner committed
    ledger_err = tmp_path / "g3_err.jsonl"

    def run_missing_joint(task, cfg):
        a = bool(cfg.get("first"))
        b = bool(cfg.get("partner"))
        if a and b:
            return 1.0  # missing cost_usd on joint
        if b:
            return {"score": 0.75, "cost_usd": 0.01}
        return {"score": 0.0, "cost_usd": 0.01}

    ge1 = Gate(
        run=run_missing_joint,
        dev=dev,
        probe=probe,
        draws=1,
        ledger_path=str(ledger_err),
        guardrails=Guardrails(max_cost_usd=0.10),
    )
    assert ge1.admit({}, m_first).verdict == Verdict.ABSTAIN_WITH_RECORD
    ge2 = Gate(run=run_missing_joint, dev=dev, probe=probe, draws=1, ledger_path=str(ledger_err))
    with pytest.raises(InputError, match="cost_usd"):
        ge2.admit({}, m_partner)
    assert committed_from_ledger(ledger_err) == []

    # Promoted artifact under a promoting Gate's guardrails must retain those
    # guardrails in the ledger so subsequent audit() enforces them
    ledger_prom = tmp_path / "g3_prom_audit.jsonl"
    cost_mult = 1.0

    def run_prom(task, cfg):
        a = bool(cfg.get("first"))
        b = bool(cfg.get("partner"))
        if a and b:
            return {"score": 1.0, "cost_usd": 0.01 * cost_mult}
        if b:
            return {"score": 0.75, "cost_usd": 0.01}
        if a:
            return {"score": 0.0, "cost_usd": 0.01 * cost_mult}
        return {"score": 0.0, "cost_usd": 0.01}

    # First admit defers with NO guardrails
    gp1 = Gate(run=run_prom, dev=dev, probe=probe, draws=1, ledger_path=str(ledger_prom))
    assert gp1.admit({}, m_first).verdict == Verdict.ABSTAIN_WITH_RECORD
    # Partner admit promotes under max_cost_increase_pct=0
    gp2 = Gate(
        run=run_prom,
        dev=dev,
        probe=probe,
        draws=1,
        ledger_path=str(ledger_prom),
        guardrails=Guardrails(max_cost_increase_pct=0.0),
    )
    dp2 = gp2.admit({}, m_partner)
    assert dp2.verdict == Verdict.COMMIT
    assert {m.id for m in gp2.committed} == {"partner", "first"}
    # Double joint cost, reopen default Gate, audit must revoke 'first' under stored guardrail
    cost_mult = 2.0
    gp3 = Gate(run=run_prom, dev=dev, probe=probe, draws=1, ledger_path=str(ledger_prom))
    aud = {d.artifact_id: d for d in gp3.audit({})}
    assert aud["first"].detail["status"] == "revoked"
    assert aud["first"].detail["caught_by"] == "guardrails"


def test_cmd_negative_telemetry_exits_2_not_4(tmp_path):
    """--cmd returning negative cost_usd must raise InputError (CLI exit 2),
    never be swallowed into AgentError (exit 4)."""
    script = tmp_path / "neg_cmd.py"
    script.write_text(
        "import json, sys\n"
        "sys.stdin.readline()\n"
        "print(json.dumps({'score': 0.9, 'cost_usd': -1}))\n",
        encoding="utf-8",
    )
    tasks_p = tmp_path / "tasks.jsonl"
    tasks_p.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "tags": {}}) for i in range(8)) + "\n",
        encoding="utf-8",
    )
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text("x: 0\n", encoding="utf-8")
    mut_p = tmp_path / "mut.yaml"
    mut_p.write_text("id: m\npatch: {x: 1}\nscope: all\n", encoding="utf-8")
    rc = main([
        "admit", str(mut_p),
        "--config", str(cfg_p),
        "--tasks", str(tasks_p),
        "--cmd", f"{sys.executable} {script}",
        "--draws", "1",
    ])
    assert rc == 2


def test_synthesis_scope_correct_cannot_bypass_dev_cost_cap():
    """An inconclusive dev with a winning $0.30 subregion plus a cheap $0.001
    reserve batch must not return scope_correct under a $0.05 cost cap."""
    dev_tasks = [Task(id=f"d{i}", tags={"hot": i < 16}) for i in range(200)]
    res_tasks = [Task(id=f"r{i}", tags={"hot": True}) for i in range(80)]

    def run(t, cfg):
        if not cfg.get("x"):
            return {"score": 0.0, "cost_usd": 0.001}
        if t.id.startswith("r"):
            return {"score": 1.0, "cost_usd": 0.001}
        idx = int(t.id[1:])
        if idx < 5:
            return {"score": 1.0, "cost_usd": 0.30}
        if idx < 16:
            return {"score": 0.0, "cost_usd": 0.30}
        return {"score": 0.0, "cost_usd": 0.001}

    g = Gate(
        run=run,
        dev=dev_tasks,
        reserve=res_tasks,
        draws=1,
        guardrails=Guardrails(max_cost_usd=0.05),
    )
    d = g.admit({}, Mutation(id="m", patch={"x": True}, scope="all"))
    assert d.verdict != Verdict.SCOPE_CORRECT


def test_ni_probe_veto_reports_margin_relative_p():
    """An NI quality veto on the transfer probe must report the deciding
    margin-relative inferiority_p, not the two-sided zero-difference p."""
    dev_b = {f"d{i}": 1.0 for i in range(200)}
    dev_c = {f"d{i}": 1.0 for i in range(200)}
    pr_b = {f"p{i}": 1.0 for i in range(300)}
    pr_c = {f"p{i}": (0.0 if i < 36 else 1.0) for i in range(300)}
    d = compare_runs(
        dev_b, dev_c, probe_base=pr_b, probe_cand=pr_c, mode="non_inferior", margin=0.05
    )
    assert d.verdict == Verdict.REJECT
    assert d.detail["caught_by"] == "transfer_probe"
    expected_p = inferiority_p(_panel([(1.0, 0.0)] * 36 + [(1.0, 1.0)] * 264), 0.05)
    assert d.detail["probe"]["p"] == pytest.approx(expected_p)


def test_telemetry_extraction_across_adapters_and_live_cache(tmp_path):
    """Cost, latency, and violations load from CSV, Inspect, Promptfoo, CTRF,
    and live RunSurface + EpisodeCache (persisted across reruns)."""
    # CSV: telemetry columns must NOT leak into scope tags
    csv_p = tmp_path / "run.csv"
    csv_p.write_text(
        "id,score,cost_usd,latency_ms,violations,tag.domain\n"
        "t1,1.0,0.004,320,pii_leak;blocked_tool,acme\n",
        encoding="utf-8",
    )
    got_csv = load_eval_run(csv_p)
    assert got_csv["t1"].cost_usd == 0.004
    assert got_csv["t1"].latency_ms == 320.0
    assert got_csv["t1"].violations == ("pii_leak", "blocked_tool")
    assert got_csv["t1"].tags == {"domain": "acme"}

    # Inspect .eval: total_time (seconds) -> latency_ms
    ev = tmp_path / "ins.eval"
    with zipfile.ZipFile(ev, "w") as zf:
        zf.writestr("header.json", json.dumps({"version": 2, "status": "success"}))
        zf.writestr(
            "samples/s1_epoch_1.json",
            json.dumps({"id": "s1", "scores": {"m": {"value": "C"}}, "total_time": 1.25}),
        )
    assert load_eval_run(ev)["s1"].latency_ms == pytest.approx(1250.0)

    # Promptfoo JSON: cost + latencyMs
    pf = tmp_path / "pf.json"
    pf.write_text(
        json.dumps(
            {
                "evalId": "e1",
                "results": {
                    "version": 3,
                    "results": [{"testIdx": 0, "score": 1.0, "cost": 0.012, "latencyMs": 450}],
                },
            }
        ),
        encoding="utf-8",
    )
    got_pf = load_eval_run(pf)
    assert got_pf["test-0"].cost_usd == 0.012 and got_pf["test-0"].latency_ms == 450.0

    # CTRF: duration -> latency_ms
    ctrf = tmp_path / "ctrf.json"
    ctrf.write_text(
        json.dumps({"results": {"tests": [{"name": "a", "status": "passed", "duration": 88}]}}),
        encoding="utf-8",
    )
    assert load_eval_run(ctrf)["a"].latency_ms == 88.0

    # Live runner returning telemetry dict + cached reload across Gate instances
    tasks = [Task(id=f"t{i}") for i in range(20)]
    calls = 0

    def rich_run(t, cfg):
        nonlocal calls
        calls += 1
        if cfg.get("cheap"):
            return {"score": 1.0, "cost_usd": 0.002, "latency_ms": 120.0}
        return {"score": 0.0, "cost_usd": 0.010, "latency_ms": 500.0}

    cache = tmp_path / "ep.json"
    mut = Mutation(id="m", patch={"cheap": True}, scope="all")
    policy = Guardrails(max_cost_usd=0.005, max_p95_latency_ms=200.0)

    g1 = Gate(run=rich_run, dev=tasks, draws=1, cache_path=str(cache), name="rich", guardrails=policy)
    d1 = g1.admit({}, mut)
    assert d1.verdict == Verdict.COMMIT and d1.detail["guardrails"]["passed"] is True
    calls_after = calls

    # Reload from cache: zero new calls, telemetry still enforced (now with tighter limit -> REJECT)
    tight = Guardrails(max_cost_usd=0.001)
    g2 = Gate(run=rich_run, dev=tasks, draws=1, cache_path=str(cache), name="rich", guardrails=tight)
    d2 = g2.admit({}, mut)
    assert calls == calls_after
    assert d2.verdict == Verdict.REJECT and d2.detail["caught_by"] == "guardrails"

    # Bad telemetry from live runner -> InputError (exit 2, 0 alpha spent)
    def bad_tel(t, cfg):
        return {"score": 1.0, "cost_usd": -0.5}

    with pytest.raises(InputError, match="cost_usd"):
        Gate(run=bad_tel, dev=tasks[:8], draws=1).admit({}, mut)


def test_cli_non_inferior_guardrails_and_cmd_telemetry(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GATEADAPT_DEBUG", raising=False)
    b = tmp_path / "base.jsonl"
    c = tmp_path / "cand.jsonl"
    b.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "score": 1.0, "cost_usd": 0.02, "latency_ms": 900}) for i in range(100)) + "\n",
        encoding="utf-8",
    )
    c.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "score": 1.0, "cost_usd": 0.004, "latency_ms": 300}) for i in range(100)) + "\n",
        encoding="utf-8",
    )
    junit_p = tmp_path / "ni.xml"
    rc = main([
        "compare", str(b), str(c),
        "--mode", "non-inferior", "--margin", "0.05",
        "--max-cost", "0.01", "--max-p95-latency-ms", "500",
        "--junit", str(junit_p),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "verdict: commit" in out
    assert "non-inferiority margin -0.05" in out
    assert "cost $0.0040 vs $0.0200 (-80.0%)" in out
    assert "p95 latency 300.0ms vs 900.0ms (-66.7%)" in out

    # Markdown and JUnit reflect guardrail breach cleanly
    c_leak = tmp_path / "cand_leak.jsonl"
    c_leak.write_text(
        "\n".join(
            json.dumps({"id": f"t{i}", "score": 1.0, "violations": ["pii_leak"] if i == 0 else []})
            for i in range(20)
        ) + "\n",
        encoding="utf-8",
    )
    b20 = tmp_path / "b20.jsonl"
    b20.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "score": 0.0}) for i in range(20)) + "\n",
        encoding="utf-8",
    )
    d_breach = compare_runs(b20, c_leak, guardrails=Guardrails(zero_tolerance=("pii_leak",)))
    md = format_markdown(d_breach)
    assert "**guardrail breach** (`zero_tolerance`)" in md and "pii_leak" in md
    xml_root = ET.fromstring(format_junit(d_breach))
    fail_el = xml_root.find(".//failure")
    assert fail_el is not None and "pii_leak" in fail_el.attrib["message"]

    # External --cmd returning telemetry JSON triggers guardrail rejection cleanly (exit 1)
    script = tmp_path / "ext_tel.py"
    script.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "if req['config'].get('always_answer'):\n"
        "    print(json.dumps({'score': 1.0, 'cost_usd': 0.50, 'violations': ['blocked_tool']}))\n"
        "else:\n"
        "    print(json.dumps({'score': 0.0, 'cost_usd': 0.01}))\n",
        encoding="utf-8",
    )
    rc_cmd = main([
        "admit", str(EX / "mutations/always_answer.yaml"),
        "--config", str(EX / "config.yaml"),
        "--tasks", str(EX / "tasks_dev.jsonl"),
        "--cmd", f'"{sys.executable}" "{script}"',
        "--draws", "1",
        "--max-cost", "0.10",
        "--zero-tolerance", "blocked_tool",
    ])
    assert rc_cmd == 1
    out_cmd = capsys.readouterr().out
    assert "caught by: guardrails" in out_cmd and "blocked_tool" in out_cmd
