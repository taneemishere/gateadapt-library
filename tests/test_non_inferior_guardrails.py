"""Tests for non-inferiority mode and guardrail metrics (cost, latency, zero-tolerance safety)."""

from __future__ import annotations

import json
import random
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from gateadapt import (
    Gate,
    Guardrails,
    Mutation,
    Task,
    Verdict,
    compare_runs,
    eval_pair,
    format_junit,
    format_markdown,
    load_eval_run,
    non_inferiority_needed,
    non_inferiority_p,
)
from gateadapt.cli import main
from gateadapt.errors import AgentError, InputError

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
                    # Guard exact boundary floating jitter within 1e-12
                    if abs(p - alpha / 2) > 1e-9:
                        assert (lo > -margin) == (p < alpha / 2), (n, losses, alpha, margin, lo, p)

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
                if abs(p - alpha / 2) > 1e-9:
                    assert (lo > -margin) == (p < alpha / 2)


def test_non_inferiority_null_calibration():
    """Under H0 (true regression == -margin), false commits stay near or under
    nominal one-sided alpha/2 = 0.025 on both 100%-baseline and noisy panels."""
    rng = random.Random(42)
    margin = 0.05
    n = 100
    trials = 600

    # Monotone regression from 100% baseline: wins always 0, losses ~ Bin(n, margin)
    fc_mono = 0
    for _ in range(trials):
        losses = sum(1 for _ in range(n) if rng.random() < margin)
        res = _panel([(1.0, 0.0)] * losses + [(1.0, 1.0)] * (n - losses))
        if res.non_inferiority_ci(0.95)[0] > -margin:
            fc_mono += 1
    assert fc_mono / trials <= 0.045, fc_mono

    # Independent Bernoulli arms around 0.8 vs 0.75
    fc_ind = 0
    for _ in range(trials):
        outcomes = [(float(rng.random() < 0.8), float(rng.random() < 0.75)) for _ in range(n)]
        res = _panel(outcomes)
        if res.non_inferiority_ci(0.95)[0] > -margin:
            fc_ind += 1
    assert fc_ind / trials <= 0.05, fc_ind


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


def test_guardrail_refuses_missing_telemetry():
    """A configured cost or latency guardrail must never pass silently when
    the eval data carries no cost/latency telemetry."""
    base = {f"t{i}": 0.0 for i in range(20)}
    cand = {f"t{i}": 1.0 for i in range(20)}
    with pytest.raises(InputError, match="no dev tasks reported cost_usd"):
        compare_runs(base, cand, guardrails=Guardrails(max_cost_usd=0.05))
    with pytest.raises(InputError, match="no dev tasks reported latency_ms"):
        compare_runs(base, cand, guardrails=Guardrails(max_p95_latency_ms=500.0))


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

    # Bad telemetry from live runner -> AgentError
    def bad_tel(t, cfg):
        return {"score": 1.0, "cost_usd": -0.5}

    with pytest.raises(AgentError, match="cost_usd"):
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
