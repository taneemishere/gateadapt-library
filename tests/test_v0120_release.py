"""Comprehensive test suite for GateAdapt v0.12.0 features and P0/P1 fixes."""

from __future__ import annotations

import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from gateadapt import (
    ELOND,
    Gate,
    Guardrails,
    Mutation,
    PairedResult,
    Task,
    Verdict,
    audit_multi_metric_runs,
    betting_ni_e,
    betting_superiority_e,
    compare_runs,
    detect_format,
    eval_pair,
    evaluate_multi_metric,
    format_junit,
    format_markdown,
    load_eval_run,
    merge_fragments,
    non_inferiority_p,
    read_ledger,
    tasks_needed,
    write_fragment,
)
from gateadapt.cli import main
from gateadapt.errors import InputError


def _make_pair(base: list[float], cand: list[float], prefix: str = "t") -> PairedResult:
    tasks = [Task(id=f"{prefix}{i}", tags={}) for i in range(len(base))]
    return eval_pair(tasks, lambda t: (base[int(t.id[len(prefix) :])], cand[int(t.id[len(prefix) :])]))


# ---------------------------------------------------------------------------
# 1. Canonical sha256(task_id) betting order & exact mixed binary NI
# ---------------------------------------------------------------------------


def test_betting_e_and_mixed_binary_ni_are_order_invariant():
    n = 60
    rng = random.Random(42)
    base = [0.0 if i < 20 else 1.0 for i in range(n)]
    cand = [1.0 if i < 16 else (0.0 if i < 24 else 1.0) for i in range(n)]
    ids = [f"task-{i:03d}" for i in range(n)]

    tasks_a = [Task(id=tid, tags={}) for tid in ids]
    scores = {tid: (base[i], cand[i]) for i, tid in enumerate(ids)}
    res_a = eval_pair(tasks_a, lambda t: scores[t.id])

    ids_shuf = list(ids)
    rng.shuffle(ids_shuf)
    tasks_b = [Task(id=tid, tags={}) for tid in ids_shuf]
    res_b = eval_pair(tasks_b, lambda t: scores[t.id])

    assert res_a.binary and res_a.wins > 0 and res_a.losses > 0
    assert betting_superiority_e(res_a) == pytest.approx(betting_superiority_e(res_b), rel=1e-12)
    assert betting_ni_e(res_a, 0.15) == pytest.approx(betting_ni_e(res_b, 0.15), rel=1e-12)
    assert non_inferiority_p(res_a, 0.15) == pytest.approx(non_inferiority_p(res_b, 0.15), rel=1e-12)
    assert res_a.non_inferiority_ci(0.95) == pytest.approx(res_b.non_inferiority_ci(0.95), rel=1e-12)


def test_mixed_binary_ni_uses_exact_betting_martingale_and_is_more_conservative_than_tango():
    # Per-item mixed binary (w > 0, l > 0) routes through exact betting martingale;
    # aggregate-count PairedResult (per_item=[]) keeps Tango fallback.
    base = [1.0] * 40 + [0.0] * 40
    cand = [1.0] * 38 + [0.0] * 2 + [1.0] * 4 + [0.0] * 36  # w=4, l=2, diff=+0.025
    res_item = _make_pair(base, cand)
    res_agg = PairedResult(
        n=res_item.n,
        wins=res_item.wins,
        losses=res_item.losses,
        diff=res_item.diff,
        diff_se=res_item.diff_se,
        per_item=[],
        binary=True,
    )
    p_bet = non_inferiority_p(res_item, margin=0.05)
    p_tango = non_inferiority_p(res_agg, margin=0.05)
    # Exact finite-sample betting NI is conservative relative to asymptotic Tango
    assert p_bet >= p_tango


# ---------------------------------------------------------------------------
# 2. --bounds LO:HI (single-metric, multi-metric, out-of-range exit 2)
# ---------------------------------------------------------------------------


def test_bounds_single_and_multi_metric_original_units_and_out_of_range(tmp_path: Path):
    base_f = tmp_path / "base.jsonl"
    cand_f = tmp_path / "cand.jsonl"
    n = 24
    b_rows = [{"id": f"q{i}", "scores": {"rubric": 3.0, "safety": 80.0}} for i in range(n)]
    c_rows = [{"id": f"q{i}", "scores": {"rubric": 4.5, "safety": 82.0}} for i in range(n)]
    base_f.write_text("\n".join(json.dumps(r) for r in b_rows) + "\n", encoding="utf-8")
    cand_f.write_text("\n".join(json.dumps(r) for r in c_rows) + "\n", encoding="utf-8")

    # Single-metric 1:5 rubric
    d = compare_runs(base_f, cand_f, scorer="rubric", bounds="1:5", artifact_id="rubric-1-5")
    assert d.verdict == Verdict.COMMIT
    assert d.detail["diff"] == pytest.approx(1.5, abs=1e-6)
    assert d.detail["bounds"] == [1.0, 5.0]
    assert d.detail["ci"][0] > 0.0

    # Multi-metric with per-metric bounds [LO:HI]
    d_mm = compare_runs(
        base_f,
        cand_f,
        metrics=["rubric:superiority[1:5]", "safety:non-inferior:25[0:100]"],
        artifact_id="mm-bounded",
    )
    assert d_mm.verdict == Verdict.COMMIT
    r_ent = next(m for m in d_mm.detail["metrics"] if m["name"] == "rubric")
    s_ent = next(m for m in d_mm.detail["metrics"] if m["name"] == "safety")
    assert r_ent["diff"] == pytest.approx(1.5, abs=1e-6)
    assert s_ent["diff"] == pytest.approx(2.0, abs=1e-6)
    assert s_ent["margin"] == pytest.approx(25.0, abs=1e-6)

    # Out-of-range score exits 2 naming offending task BEFORE spending alpha
    bad_f = tmp_path / "bad.jsonl"
    bad_rows = list(c_rows)
    bad_rows[7] = {"id": "q7", "scores": {"rubric": 5.5, "safety": 82.0}}
    bad_f.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"

    with pytest.raises(InputError, match="q7"):
        compare_runs(base_f, bad_f, scorer="rubric", bounds="1:5", ledger_path=ledger)
    assert not ledger.exists()

    rc = main(["compare", str(base_f), str(bad_f), "--scorer", "rubric", "--bounds", "1:5"])
    assert rc == 2


# ---------------------------------------------------------------------------
# 3. e-LOND (single + multi-metric mean composite + e-Holm labels)
# ---------------------------------------------------------------------------


def test_elond_single_metric_and_multi_metric_mean_composite_and_eholm(tmp_path: Path):
    el = ELOND(alpha=0.05)
    a1 = el.peek_alpha()
    assert a1 == pytest.approx(0.05 * 0.437490165, rel=1e-6)
    el.observe(100.0, discovered=True)
    # R_1 = 1 -> multiplier = (1 + 1) = 2
    a2 = el.peek_alpha()
    assert a2 == pytest.approx(0.05 * (0.437490165 / (2**1.6)) * 2.0, rel=1e-6)

    # Single-metric e-LOND via compare_runs with strong win commits
    n = 80
    base = {f"t{i}": 0.0 for i in range(n)}
    cand = {f"t{i}": (1.0 if i < 65 else 0.0) for i in range(n)}
    d = compare_runs(base, cand, multiplicity="e-lond", alpha=0.05, artifact_id="elond-1")
    assert d.verdict == Verdict.COMMIT
    assert d.detail["multiplicity"] == "e_lond"
    assert "ci95" not in d.detail  # alpha_t != 0.05 -> ci95 MUST be omitted

    # Multi-metric holm under e-LOND: uses mean composite (1/S)*sum(E_s), NOT max/S,
    # and labels winning metrics via e-Holm.
    # Craft two metrics whose individual e-values are each above 1/alpha_t but let's also
    # verify composite E = mean(E_s) explicitly.
    m1 = _make_pair([0.0] * 60 + [1.0] * 20, [1.0] * 80)
    m2 = _make_pair([0.0] * 30 + [1.0] * 50, [1.0] * 80)
    g1 = _make_pair([1.0] * 80, [1.0] * 80)
    d_mm = evaluate_multi_metric(
        {"m1": m1, "m2": m2, "g1": g1},
        ["m1:superiority", "m2:superiority", "g1:non-inferior:0.10"],
        metric_policy="holm",
        multiplicity="e-lond",
        alpha=0.05,
        artifact_id="elond-holm",
    )
    assert d_mm.verdict == Verdict.COMMIT
    e1 = betting_superiority_e(m1)
    e2 = betting_superiority_e(m2)
    e_g1 = betting_ni_e(g1, 0.10)
    expected_comp = min(0.5 * (e1 + e2), e_g1)
    assert d_mm.detail["e"] == pytest.approx(expected_comp, rel=1e-4)
    assert "m1" in d_mm.detail["winning_metrics"]
    # Verify e-Holm label thresholds: rank 1 requires 2 / alpha_t, rank 2 requires 1 / alpha_t
    m1_ent = next(m for m in d_mm.detail["metrics"] if m["name"] == "m1")
    m2_ent = next(m for m in d_mm.detail["metrics"] if m["name"] == "m2")
    assert m1_ent["e_threshold"] == pytest.approx(2.0 / d_mm.detail["alpha"], rel=1e-3)
    assert m2_ent["e_threshold"] == pytest.approx(1.0 / d_mm.detail["alpha"], rel=1e-3)


# ---------------------------------------------------------------------------
# 4. Panel-overlap tracking across EVERY prior family entry + strict mode
# ---------------------------------------------------------------------------


def test_panel_overlap_checks_every_prior_family_entry(tmp_path: Path):
    ledger = tmp_path / "ledger.jsonl"
    # PR 1: panel A (a0..a29)
    base_a = {f"a{i}": 0.0 for i in range(30)}
    cand_a = {f"a{i}": 1.0 for i in range(30)}
    d1 = compare_runs(
        base_a, cand_a, family="fam", artifact_id="pr-1", multiplicity="saffron", ledger_path=ledger
    )
    assert "panel_overlap" not in d1.detail

    # PR 2: completely disjoint panel B (b0..b29)
    base_b = {f"b{i}": 0.0 for i in range(30)}
    cand_b = {f"b{i}": 1.0 for i in range(30)}
    d2 = compare_runs(
        base_b, cand_b, family="fam", artifact_id="pr-2", multiplicity="saffron", ledger_path=ledger
    )
    assert "panel_overlap" not in d2.detail

    # PR 3: reuses panel A (even though PR 2 was disjoint!) -> MUST detect overlap with PR 1!
    d3 = compare_runs(
        base_a, cand_a, family="fam", artifact_id="pr-3", multiplicity="saffron", ledger_path=ledger
    )
    assert "panel_overlap" in d3.detail
    assert "pr-1" in d3.detail["panel_overlap"]["overlapping_artifacts"]
    assert d3.detail["panel_overlap"]["max_overlap_tasks"] == 30

    md = format_markdown(d3)
    assert "shared panel overlap under SAFFRON" in md

    # Strict mode fails closed (exit 2) before touching ledger
    before = ledger.read_text(encoding="utf-8")
    with pytest.raises(InputError, match="panel overlap"):
        compare_runs(
            base_a,
            cand_a,
            family="fam",
            artifact_id="pr-4",
            multiplicity="saffron",
            ledger_path=ledger,
            strict_panel_disjoint=True,
        )
    assert ledger.read_text(encoding="utf-8") == before


# ---------------------------------------------------------------------------
# 5. SAFFRON / e-LOND ledger merge: re-decides commit & rewrites alpha/ci
# ---------------------------------------------------------------------------


def test_saffron_merge_rewrites_alpha_ci_and_refuses_stale_commit(tmp_path: Path):
    ledger = tmp_path / "ledger.jsonl"

    # Two concurrent PR fragments evaluated read-only against empty ledger (both see step 1 alpha_1)
    # PR 1: non-committing with p=1.0 > lam=0.5 (1 win, 1 loss) -> advances SAFFRON step without
    # candidate credit, dropping step 2 alpha_2 from ~0.00547 to ~0.00180!
    frag1: dict = {}
    compare_runs(
        {f"a{i}": (1.0 if i == 1 else 0.0) for i in range(20)},
        {f"a{i}": (1.0 if i == 0 else 0.0) for i in range(20)},
        family="fam-s",
        artifact_id="pr-1",
        multiplicity="saffron",
        ledger_path=ledger,
        ledger_read_only=True,
        fragment_out=frag1,
    )
    # PR 2: borderline win that passes at alpha_1 (~0.00547) but FAILS at alpha_2 (~0.00180)!
    # 9 wins / 0 losses -> sign_test_p(9, 0) = 2 / 512 = 0.00390625 -> < 0.00547 but > 0.00180!
    frag2: dict = {}
    d2 = compare_runs(
        {f"b{i}": 0.0 for i in range(20)},
        {f"b{i}": (1.0 if i < 9 else 0.0) for i in range(20)},
        family="fam-s",
        artifact_id="pr-2",
        multiplicity="saffron",
        ledger_path=ledger,
        ledger_read_only=True,
        fragment_out=frag2,
    )
    assert d2.verdict == Verdict.COMMIT  # passed at provisional alpha_1

    # PR 3: strong win (18 wins / 0 losses -> p ~ 7.6e-6) passes even at alpha_2 -> merges AND rewrites alpha/ci!
    frag3: dict = {}
    d3 = compare_runs(
        {f"c{i}": 0.0 for i in range(20)},
        {f"c{i}": (1.0 if i < 18 else 0.0) for i in range(20)},
        family="fam-s",
        artifact_id="pr-3",
        multiplicity="saffron",
        ledger_path=ledger,
        ledger_read_only=True,
        fragment_out=frag3,
    )
    assert d3.verdict == Verdict.COMMIT
    alpha_frag3 = d3.detail["alpha"]

    f1 = tmp_path / "f1.json"
    f2 = tmp_path / "f2.json"
    f3 = tmp_path / "f3.json"
    frag1["pr_number"] = 1
    frag2["pr_number"] = 2
    frag3["pr_number"] = 3
    write_fragment(f1, frag1)
    write_fragment(f2, frag2)
    write_fragment(f3, frag3)

    res = merge_fragments(ledger, [f1, f2, f3])
    merged_ids = [m["mutation_id"] for m in res["merged"]]
    refused_ids = [r["mutation_id"] for r in res["refused"]]
    assert merged_ids == ["pr-1", "pr-3"]
    assert refused_ids == ["pr-2"]
    assert res["refused"][0]["reason"] == "fdr_level_changed"

    # Inspect persisted ledger for pr-3: alpha and ci_level MUST match merged step 2, NOT stale alpha_frag3!
    events = read_ledger(ledger)
    pr3_fdr = [e for e in events if e.get("event") == "fdr_step"][-1]
    pr3_verdict = [
        e for e in events if e.get("event") == "verdict" and e["artifact"]["id"] == "pr-3"
    ][-1]
    assert pr3_fdr["alpha"] < alpha_frag3
    assert pr3_fdr["alpha_fragment"] == pytest.approx(alpha_frag3, abs=1e-6)
    assert pr3_verdict["detail"]["alpha"] == pytest.approx(pr3_fdr["alpha"], abs=1e-6)
    assert pr3_verdict["detail"]["alpha_recomputed_on_merge"] is True
    assert pr3_verdict["detail"]["ci_level_fragment"] == pytest.approx(1.0 - alpha_frag3, abs=1e-6)
    assert "ci_fragment" in pr3_verdict["detail"]
    assert "ci" not in pr3_verdict["detail"]
    assert "ci95" not in pr3_verdict["detail"]


# ---------------------------------------------------------------------------
# 6. pytest JUnit XML input adapter + richer per-metric JUnit output
# ---------------------------------------------------------------------------


def _write_junit(path: Path, cases: list[tuple[str, str, str, float | None]]) -> Path:
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite", {"name": "pytest"})
    for cls, name, outcome, secs in cases:
        attrs = {"classname": cls, "name": name}
        if secs is not None:
            attrs["time"] = f"{secs:.3f}"
        tc = ET.SubElement(suite, "testcase", attrs)
        if outcome == "fail":
            ET.SubElement(tc, "failure", {"message": "assert False"})
        elif outcome == "error":
            ET.SubElement(tc, "error", {"message": "boom"})
        elif outcome == "skip":
            ET.SubElement(tc, "skipped", {"message": "xfail"})
    path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return path


def test_junit_input_adapter_defaults_duplicates_trials_and_time_opt_in(tmp_path: Path):
    base_cases = [("tests.test_agent", f"test_case_{i}", "fail" if i < 12 else "pass", 0.25) for i in range(16)]
    cand_cases = [("tests.test_agent", f"test_case_{i}", "pass", 0.15) for i in range(16)]
    b_xml = _write_junit(tmp_path / "base.xml", base_cases)
    c_xml = _write_junit(tmp_path / "cand.xml", cand_cases)

    assert detect_format(b_xml) == "junit"

    # Default: time is NOT mapped to latency_ms
    loaded_default = load_eval_run(b_xml)
    assert loaded_default["tests.test_agent::test_case_0"].score == 0.0
    assert loaded_default["tests.test_agent::test_case_15"].score == 1.0
    assert loaded_default["tests.test_agent::test_case_0"].latency_ms is None

    # Opt-in: --junit-time-as-latency maps seconds -> ms
    loaded_lat = load_eval_run(b_xml, junit_time_as_latency=True)
    assert loaded_lat["tests.test_agent::test_case_0"].latency_ms == pytest.approx(250.0)

    # compare_runs end-to-end auto-detects JUnit XML and commits
    d = compare_runs(b_xml, c_xml, artifact_id="pytest-pr")
    assert d.verdict == Verdict.COMMIT

    # Skipped testcase causes mismatch unless --intersect is passed
    b_skip = _write_junit(
        tmp_path / "b_skip.xml",
        base_cases[:-1] + [("tests.test_agent", "test_case_15", "skip", 0.1)],
    )
    with pytest.raises(InputError):
        compare_runs(b_skip, c_xml)
    d_int = compare_runs(b_skip, c_xml, intersect=True)
    assert d_int.verdict == Verdict.COMMIT

    # Repeated classname::name (pytest reruns) exits 2 unless --trials is set!
    dup_base = _write_junit(tmp_path / "dup_b.xml", base_cases + base_cases)
    dup_cand = _write_junit(tmp_path / "dup_c.xml", cand_cases + cand_cases)
    with pytest.raises(InputError, match="--trials"):
        load_eval_run(dup_base)
    assert main(["compare", str(dup_base), str(dup_cand)]) == 2
    assert main(["compare", str(dup_base), str(dup_cand), "--trials"]) == 0


def test_richer_junit_output_per_metric_and_guardrails():
    n = 40
    m1 = _make_pair([0.0] * 15 + [1.0] * (n - 15), [1.0] * n)
    m2 = _make_pair([1.0] * n, [0.0] * 25 + [1.0] * (n - 25))
    d = evaluate_multi_metric(
        {"acc": m1, "faith": m2},
        ["acc:superiority", "faith:non-inferior:0.05"],
        artifact_id="pr-99",
        guardrails=Guardrails(max_cost_usd=0.01),
        meta_pairs=[(f"t{i}", {"cost_usd": 0.005}, {"cost_usd": 0.05}) for i in range(n)],
    )
    xml_str = format_junit(d, suite_name="gateadapt.compare")
    root = ET.fromstring(xml_str)
    suite = root.find("testsuite")
    assert suite is not None
    tcs = suite.findall("testcase")
    names = [(tc.attrib["classname"], tc.attrib["name"]) for tc in tcs]
    assert ("gateadapt.compare", "pr-99") in names
    assert ("gateadapt.compare.metric", "pr-99::acc") in names
    assert ("gateadapt.compare.metric", "pr-99::faith") in names
    assert ("gateadapt.compare.guardrail", "pr-99::dev:max_cost_usd") in names
    assert int(suite.attrib["tests"]) == len(tcs)


# ---------------------------------------------------------------------------
# 7. Cloud Devin P0/P1 fixes (power, NI α/2 table, audit_multi_metric_runs,
#    mixed-ledger Gate.audit, --max-p95-ms, --fail-on, --pass-k note)
# ---------------------------------------------------------------------------


def test_power_stat_sign_and_min_n_floor(tmp_path: Path, capsys):
    # Low-variance continuous pilot MUST NOT recommend n=1 (floored at max(min_exact_n, min_n))
    b_cont = tmp_path / "b_cont.jsonl"
    c_cont = tmp_path / "c_cont.jsonl"
    b_cont.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "score": 0.50 + 0.005 * (i % 3)}) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    c_cont.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "score": 0.60 + 0.004 * (i % 2)}) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    assert tasks_needed(effect=0.10, diff_sd=0.02, min_n=12) >= 12
    assert tasks_needed(effect=0.10, diff_sd=0.02, min_n=1) >= 6

    # --stat sign on continuous pilot MUST fail closed (exit 2)
    rc_bad = main(
        ["power", "--effect", "0.10", "--baseline", str(b_cont), "--candidate", str(c_cont), "--stat", "sign"]
    )
    assert rc_bad == 2
    assert "binary" in capsys.readouterr().err

    # --stat z on continuous pilot floors at --min-n (default 8)
    rc_ok = main(
        ["power", "--effect", "0.10", "--baseline", str(b_cont), "--candidate", str(c_cont), "--min-n", "12"]
    )
    assert rc_ok == 0
    out = capsys.readouterr().out
    assert "paired tasks needed: 12" in out

    # --stat sign on binary pilot succeeds
    b_bin = tmp_path / "b_bin.jsonl"
    c_bin = tmp_path / "c_bin.jsonl"
    b_bin.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "score": 0 if i < 6 else 1}) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    c_bin.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "score": 1 if i < 10 else 0}) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    rc_sign = main(
        ["power", "--effect", "0.10", "--baseline", str(b_bin), "--candidate", str(c_bin), "--stat", "sign"]
    )
    assert rc_sign == 0
    assert "sign-test" in capsys.readouterr().out


def test_ni_table_threshold_and_audit_multi_runs_and_mixed_ledger(tmp_path: Path, capsys):
    # NI table displays explicit (α/2) threshold matching one-sided p_NI
    n = 150
    acc = _make_pair([0.0] * 25 + [1.0] * (n - 25), [1.0] * n)
    faith = _make_pair([1.0] * n, [0.0] * 2 + [1.0] * (n - 2))
    d = evaluate_multi_metric(
        {"accuracy": acc, "faithfulness": faith},
        ["accuracy:superiority", "faithfulness:non-inferior:0.05"],
        alpha=0.05,
        artifact_id="pr-ni",
    )
    md = format_markdown(d)
    assert "(α/2)" in md
    assert "<details>" in md

    # audit_multi_metric populates state_after, and audit_multi_metric_runs works on files
    ledger = tmp_path / "mixed.jsonl"
    b_f = tmp_path / "b.jsonl"
    c_f = tmp_path / "c.jsonl"
    b_f.write_text(
        "\n".join(
            json.dumps({"id": f"t{i}", "scores": {"acc": 0.0 if i < 20 else 1.0, "faith": 1.0}})
            for i in range(60)
        )
        + "\n",
        encoding="utf-8",
    )
    c_f.write_text(
        "\n".join(
            json.dumps({"id": f"t{i}", "scores": {"acc": 1.0, "faith": 1.0}})
            for i in range(60)
        )
        + "\n",
        encoding="utf-8",
    )
    d_c = compare_runs(
        b_f,
        c_f,
        metrics=["acc:superiority", "faith:non-inferior:0.08"],
        artifact_id="mm-1",
        ledger_path=ledger,
    )
    assert d_c.verdict == Verdict.COMMIT

    d_aud = audit_multi_metric_runs(ledger, "mm-1", b_f, c_f)
    assert d_aud.detail["status"] == "kept"
    assert d_aud.detail["state_after"] == "committed"

    # CLI audit-multi works too
    assert main(["audit-multi", "mm-1", str(b_f), str(c_f), "--ledger", str(ledger)]) == 0

    # Mixed ledger: add a single-metric commit, then Gate.audit() routes mm-1 when provided
    # and warns without crashing when not provided
    tasks = [Task(id=f"s{i}", tags={}) for i in range(20)]
    g = Gate(run=lambda t, cfg: 1.0 if cfg.get("ok") else 0.0, dev=tasks, draws=1, ledger_path=str(ledger))
    m_single = Mutation(id="single-1", patch={"ok": True}, scope="all")
    assert g.admit({}, m_single).verdict == Verdict.COMMIT

    # Without multi_metric_results: single-1 is audited, mm-1 warns + returns unaudited_multi_metric
    res_warn = g.audit({})
    by_id = {x.artifact_id: x for x in res_warn}
    assert by_id["single-1"].detail["status"] == "kept"
    assert by_id["mm-1"].detail["status"] == "unaudited_multi_metric"
    assert "was NOT audited" in capsys.readouterr().err

    # With multi_metric_results: routes mm-1 directly to audit_multi_metric (and can revoke it!)
    bad_faith = _make_pair([1.0] * 60, [0.0] * 30 + [1.0] * 30)
    ok_acc = _make_pair([0.0] * 20 + [1.0] * 40, [1.0] * 60)
    res_routed = g.audit({}, multi_metric_results={"mm-1": {"acc": ok_acc, "faith": bad_faith}})
    by_id2 = {x.artifact_id: x for x in res_routed}
    assert by_id2["mm-1"].detail["status"] == "revoked"
    assert by_id2["mm-1"].detail["state_after"] == "revoked"
    assert by_id2["single-1"].detail["status"] == "kept"


def test_cli_max_p95_ms_alias_fail_on_and_pass_k_note(tmp_path: Path, capsys):
    b_f = tmp_path / "b.jsonl"
    c_f = tmp_path / "c.jsonl"
    b_f.write_text(
        "\n".join(
            json.dumps({"id": f"t{i}", "trials": [0.4, 0.5, 0.6], "latency_ms": 100.0})
            for i in range(16)
        )
        + "\n",
        encoding="utf-8",
    )
    c_f.write_text(
        "\n".join(
            json.dumps({"id": f"t{i}", "trials": [0.41, 0.51, 0.61], "latency_ms": 500.0})
            for i in range(16)
        )
        + "\n",
        encoding="utf-8",
    )
    # --max-p95-ms triggers guardrail REJECT (exit 1)
    rc_rej = main(["compare", str(b_f), str(c_f), "--max-p95-ms", "200"])
    assert rc_rej == 1
    out_rej = capsys.readouterr().out
    assert "guardrail breach" in out_rej

    # --fail-on never returns 0 even on REJECT
    rc_never = main(["compare", str(b_f), str(c_f), "--max-p95-ms", "200", "--fail-on", "never"])
    assert rc_never == 0
    capsys.readouterr()

    # --pass-k on continuous trials notes why pass@k was skipped, and --fail-on reject exits 0 on ABSTAIN
    rc_abs = main(["compare", str(b_f), str(c_f), "--pass-k", "3", "--fail-on", "reject", "--json"])
    assert rc_abs == 0
    payload = json.loads(capsys.readouterr().out)
    assert "pass_k_skipped_reason" in payload["detail"]["trials"]

    # Conflicting --fail-on and --abstain-ok exits 2
    rc_conf = main(["compare", str(b_f), str(c_f), "--fail-on", "never", "--abstain-ok"])
    assert rc_conf == 2


# ---------------------------------------------------------------------------
# 8. PR #9 review regression tests (all 8 findings)
# ---------------------------------------------------------------------------


def test_pr9_fix1_scoped_audit_multi_metric_runs(tmp_path: Path):
    """Scoped multi-metric artifacts must only audit in-scope tasks."""
    ledger = tmp_path / "scoped.jsonl"
    tasks_file = tmp_path / "tasks.jsonl"
    b_dev = tmp_path / "b_dev.jsonl"
    c_dev = tmp_path / "c_dev.jsonl"
    b_aud = tmp_path / "b_aud.jsonl"
    c_aud = tmp_path / "c_aud.jsonl"

    tasks = [
        {"id": f"r{i}", "tags": {"type": "refusal"}} for i in range(20)
    ] + [
        {"id": f"o{i}", "tags": {"type": "other"}} for i in range(40)
    ]
    tasks_file.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    # Dev: refusal tasks improve dramatically on acc and hold faith
    b_dev.write_text(
        "\n".join(
            json.dumps({"id": t["id"], "scores": {"acc": 0.0 if t["id"].startswith("r") else 0.5, "faith": 1.0}})
            for t in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    c_dev.write_text(
        "\n".join(
            json.dumps({"id": t["id"], "scores": {"acc": 1.0 if t["id"].startswith("r") else 0.5, "faith": 1.0}})
            for t in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    d_commit = compare_runs(
        b_dev,
        c_dev,
        tasks=tasks_file,
        scope='tags.type == "refusal"',
        metrics=["acc:superiority", "faith:non-inferior:0.20"],
        artifact_id="scoped-mm",
        ledger_path=ledger,
    )
    assert d_commit.verdict == Verdict.COMMIT

    # Audit: refusal tasks ALL regress (1 -> 0), while 40 unrelated 'other' tasks improve (0 -> 1).
    # Without scope filtering the combined panel would look positive (+0.33); with scope filtering it MUST revoke!
    b_aud.write_text(
        "\n".join(
            json.dumps({"id": t["id"], "scores": {"acc": 1.0 if t["id"].startswith("r") else 0.0, "faith": 1.0}})
            for t in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    c_aud.write_text(
        "\n".join(
            json.dumps({"id": t["id"], "scores": {"acc": 0.0 if t["id"].startswith("r") else 1.0, "faith": 1.0}})
            for t in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    # Missing tags when scope requires tags.type fails clearly
    with pytest.raises(InputError, match="cannot evaluate stored scope"):
        audit_multi_metric_runs(ledger, "scoped-mm", b_aud, c_aud)

    # Supplying tasks= filters strictly to the 20 refusal tasks and revokes!
    d_aud = audit_multi_metric_runs(ledger, "scoped-mm", b_aud, c_aud, tasks=tasks_file)
    assert d_aud.verdict == Verdict.REJECT
    assert d_aud.detail["status"] == "revoked"
    assert d_aud.detail["n"] == 20


def test_pr9_fix2_junit_missing_trial_time_rejected_by_latency_guardrail(tmp_path: Path):
    """If any repeated JUnit trial omits `time`, latency guardrail must fail closed."""
    b_xml = tmp_path / "b.xml"
    c_xml = tmp_path / "c.xml"
    b_xml.write_text(
        '<?xml version="1.0"?>\n<testsuite name="pytest">\n'
        + "\n".join(
            f'  <testcase classname="t" name="c{i}" time="0.10" />\n'
            f'  <testcase classname="t" name="c{i}" time="0.10" />'
            for i in range(10)
        )
        + "\n</testsuite>\n",
        encoding="utf-8",
    )
    # Candidate omits `time` on trial 2 of c0
    c_rows = [
        '  <testcase classname="t" name="c0" time="0.15" />',
        '  <testcase classname="t" name="c0" />',
    ] + [
        f'  <testcase classname="t" name="c{i}" time="0.15" />\n'
        f'  <testcase classname="t" name="c{i}" time="0.15" />'
        for i in range(1, 10)
    ]
    c_xml.write_text(
        '<?xml version="1.0"?>\n<testsuite name="pytest">\n' + "\n".join(c_rows) + "\n</testsuite>\n",
        encoding="utf-8",
    )
    # Without latency guardrail: allowed
    d_ok = compare_runs(b_xml, c_xml, junit_trials=True, junit_time_as_latency=True)
    assert d_ok.verdict in (Verdict.COMMIT, Verdict.ABSTAIN_WITH_RECORD, Verdict.REJECT)
    # With latency guardrail: incomplete trial timing MUST fail closed with InputError
    with pytest.raises(InputError, match="latency_ms"):
        compare_runs(
            b_xml,
            c_xml,
            junit_trials=True,
            junit_time_as_latency=True,
            guardrails=Guardrails(max_p95_latency_ms=200.0),
        )


def test_pr9_fix3_and_fix8_live_bounds_and_bounded_ni_audit(tmp_path: Path):
    """Live Gate(--bounds 1:5) normalizes rubric scores and Gate.audit scales stored NI margins."""
    from gateadapt.errors import AgentError

    ledger = tmp_path / "bounded.jsonl"
    tasks = [Task(id=f"t{i}", tags={}) for i in range(100)]

    # Live runner returning 1..5 rubric scores (diff = +0.0 on 1..5, margin = 0.4 == 0.10 normalized)
    def rubric_run(task: Task, cfg: dict) -> float:
        return 4.0 if cfg.get("v2") else 4.0

    g = Gate(
        run=rubric_run,
        dev=tasks,
        draws=1,
        mode="non_inferior",
        margin=0.4,
        bounds=(1.0, 5.0),
        ledger_path=str(ledger),
    )
    m = Mutation(id="rubric-ni", patch={"v2": True}, scope="all")
    d = g.admit({}, m)
    assert d.verdict == Verdict.COMMIT
    assert d.detail["margin"] == pytest.approx(0.4)
    assert d.detail["bounds"] == [1.0, 5.0]

    # Out-of-range live score (> 5.0) raises AgentError naming the declared [1, 5] bounds
    g_bad = Gate(run=lambda t, cfg: 6.0, dev=tasks[:12], draws=1, bounds=(1.0, 5.0))
    with pytest.raises(AgentError, match=r"\[1, 5\]"):
        g_bad.admit({}, Mutation(id="oob", patch={"v2": True}, scope="all"))

    # Audit where candidate drops by 1.0 point on 1..5 rubric (-0.25 normalized).
    # Unscaled bug would compare -0.25 >= -0.4 and falsely KEEP; fixed code compares -0.25 < -0.10 and REVOKES!
    g_aud = Gate(
        run=lambda t, cfg: 3.0 if cfg.get("v2") else 4.0,
        dev=tasks,
        draws=1,
        bounds=(1.0, 5.0),
        ledger_path=str(ledger),
    )
    aud_decisions = g_aud.audit({})
    assert len(aud_decisions) == 1
    assert aud_decisions[0].verdict == Verdict.REJECT
    assert aud_decisions[0].detail["status"] == "revoked"
    assert aud_decisions[0].detail["margin"] == pytest.approx(0.4)
    assert aud_decisions[0].detail["diff"] == pytest.approx(-1.0)


def test_pr9_fix4_elond_disables_deferred_promotion(tmp_path: Path):
    """Under e-LOND, post-commit lifecycle must NOT promote deferred artifacts via sign test."""
    dev = [Task(id=f"d{i}", tags={}) for i in range(60)]
    probe = [Task(id=f"p{i}", tags={}) for i in range(40)]

    # A has 0 solo gain (abstains -> deferred); B has strong solo gain (+0.9) and makes A+B even better (+1.0)
    def run_fn(task: Task, cfg: dict) -> float:
        has_a = bool(cfg.get("a"))
        has_b = bool(cfg.get("b"))
        if has_a and has_b:
            return 1.0
        if has_b:
            return 0.65
        return 0.1

    g = Gate(
        run=run_fn,
        dev=dev,
        probe=probe,
        draws=1,
        multiplicity="e_lond",
        alpha=0.05,
        ledger_path=str(tmp_path / "elond.jsonl"),
    )
    d_a = g.admit({}, Mutation(id="mut-a", patch={"a": True}, scope="all", family="fam"))
    assert d_a.verdict == Verdict.ABSTAIN_WITH_RECORD
    d_b = g.admit({}, Mutation(id="mut-b", patch={"b": True}, scope="all", family="fam"))
    assert d_b.verdict == Verdict.COMMIT
    # Only mut-b may be committed; mut-a must NOT be promoted outside e-LOND!
    committed_ids = [m.id for m in g.committed]
    assert "mut-b" in committed_ids
    assert "mut-a" not in committed_ids


def test_pr9_fix5_concurrent_strict_panel_disjoint_rechecked_under_lock(tmp_path: Path):
    """Strict SAFFRON panel disjointness must be re-checked under lock at publication time."""
    ledger = tmp_path / "race.jsonl"
    tasks = [Task(id=f"t{i}", tags={}) for i in range(30)]
    r_win = lambda t, cfg: 1.0 if cfg.get("ok") else 0.0  # noqa: E731

    # Simulate two concurrent processes: g2 reads empty ledger before g1 writes, then g1 publishes
    # BEFORE g2's _record acquires ledger_lock.
    g1 = Gate(
        run=r_win,
        dev=tasks,
        draws=1,
        multiplicity="saffron",
        strict_panel_disjoint=True,
        ledger_path=str(ledger),
    )
    g2 = Gate(
        run=r_win,
        dev=tasks,
        draws=1,
        multiplicity="saffron",
        strict_panel_disjoint=True,
        ledger_path=str(ledger),
    )

    orig_probe = g2._transfer_probe

    def racing_probe(*args, **kwargs):
        # While g2 is mid-evaluation (past the early check), g1 commits on the SAME panel!
        assert g1.admit({}, Mutation(id="pr-first", patch={"ok": True}, scope="all", family="race")).verdict == Verdict.COMMIT
        return orig_probe(*args, **kwargs)

    g2._transfer_probe = racing_probe  # type: ignore[method-assign]
    with pytest.raises(InputError, match="panel overlap detected"):
        g2.admit({}, Mutation(id="pr-second", patch={"ok": True}, scope="all", family="race"))

    # Ledger must contain ONLY pr-first, never pr-second, and g2's in-memory committed set rolled back
    committed_ids = [m.id for m in g2.committed]
    assert "pr-second" not in committed_ids
    raw_lines = ledger.read_text(encoding="utf-8")
    assert "pr-first" in raw_lines
    assert "pr-second" not in raw_lines


def test_pr9_fix6_and_fix7_readonly_audit_and_markdown_on_unaudited_multimetric(tmp_path: Path):
    """Read-only Gate.audit must not mutate ledger.jsonl, and format_markdown must handle unaudited_multi_metric."""
    ledger = tmp_path / "ro_audit.jsonl"
    b_f = tmp_path / "b.jsonl"
    c_f = tmp_path / "c.jsonl"
    b_f.write_text(
        "\n".join(
            json.dumps({"id": f"t{i}", "scores": {"acc": 0.0 if i < 20 else 1.0, "faith": 1.0}})
            for i in range(60)
        )
        + "\n",
        encoding="utf-8",
    )
    c_f.write_text(
        "\n".join(
            json.dumps({"id": f"t{i}", "scores": {"acc": 1.0, "faith": 1.0}})
            for i in range(60)
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        compare_runs(
            b_f,
            c_f,
            metrics=["acc:superiority", "faith:non-inferior:0.08"],
            artifact_id="mm-ro",
            ledger_path=ledger,
        ).verdict
        == Verdict.COMMIT
    )
    tasks = [Task(id=f"s{i}", tags={}) for i in range(20)]
    g_w = Gate(run=lambda t, cfg: 1.0 if cfg.get("ok") else 0.0, dev=tasks, draws=1, ledger_path=str(ledger))
    assert g_w.admit({}, Mutation(id="single-ro", patch={"ok": True}, scope="all")).verdict == Verdict.COMMIT

    before_bytes = ledger.read_bytes()

    # Read-only Gate.audit with harming multi-metric results MUST NOT modify ledger.jsonl
    g_ro = Gate(
        run=lambda t, cfg: 1.0 if cfg.get("ok") else 0.0,
        dev=tasks,
        draws=1,
        ledger_path=str(ledger),
        ledger_read_only=True,
    )
    bad_faith = _make_pair([1.0] * 60, [0.0] * 30 + [1.0] * 30)
    ok_acc = _make_pair([0.0] * 20 + [1.0] * 40, [1.0] * 60)
    res_ro = g_ro.audit({}, multi_metric_results={"mm-ro": {"acc": ok_acc, "faith": bad_faith}})
    by_id = {d.artifact_id: d for d in res_ro}
    assert by_id["mm-ro"].detail["status"] == "revoked"
    assert by_id["mm-ro"].detail["provisional"] is True
    assert ledger.read_bytes() == before_bytes

    # Also test format_markdown on unaudited_multi_metric (Fix #7: string metric names must not crash!)
    g_ro2 = Gate(
        run=lambda t, cfg: 1.0 if cfg.get("ok") else 0.0,
        dev=tasks,
        draws=1,
        ledger_path=str(ledger),
        ledger_read_only=True,
    )
    res_un = g_ro2.audit({})
    md = format_markdown(res_un)
    assert "mm-ro" in md
    assert "unaudited" in md.lower()
    assert ledger.read_bytes() == before_bytes


def test_pr9_round2_bounds_mismatch_audit_small_range_default_margin_and_no_junit_audit_multi(
    tmp_path: Path,
):
    """Verify the 3 round-2 PR #9 findings:
    1) Gate.audit fails fast before any revocation if stored bounds != Gate bounds.
    2) Omitting margin with a small live range (e.g. bounds=(0, 0.01)) uses 2% of span (0.0002).
    3) audit_multi_metric_runs rejects fmt='junit' cleanly.
    """
    ledger = tmp_path / "b_audit.jsonl"
    tasks = [Task(id=f"t{i}", tags={}) for i in range(40)]

    # 1) Admit on 1..5 rubric, then try auditing without matching --bounds -> must raise InputError before measuring
    g1 = Gate(
        run=lambda t, cfg: 4.0 if cfg.get("v2") else 2.0,
        dev=tasks,
        draws=1,
        bounds=(1.0, 5.0),
        ledger_path=str(ledger),
    )
    assert g1.admit({}, Mutation(id="rubric-m", patch={"v2": True}, scope="all")).verdict == Verdict.COMMIT

    g_mismatch = Gate(
        run=lambda t, cfg: 4.0 if cfg.get("v2") else 2.0,
        dev=tasks,
        draws=1,
        ledger_path=str(ledger),
    )
    with pytest.raises(InputError, match=r"score bounds \[1, 5\]"):
        g_mismatch.audit({})

    # 2) Small live score range (0, 0.01) with omitted margin defaults to 0.02 normalized (= 0.0002 raw)
    g_small = Gate(
        run=lambda t, cfg: 0.005,
        dev=[Task(id=f"s{i}", tags={}) for i in range(100)],
        draws=1,
        mode="non_inferior",
        bounds=(0.0, 0.01),
    )
    assert g_small.margin == pytest.approx(0.02)
    d_small = g_small.admit({}, Mutation(id="small-range", patch={"v2": True}, scope="all"))
    assert d_small.detail["margin"] == pytest.approx(0.0002)

    # 3) audit_multi_metric_runs rejects fmt='junit' clearly
    with pytest.raises(InputError, match="format 'junit'"):
        audit_multi_metric_runs(ledger, "rubric-m", tmp_path / "b.xml", tmp_path / "c.xml", fmt="junit")

    # 4) Mixed-bounds ledger: audit a selected artifact with artifact_ids=[...] while preserving full stack context
    mixed_ledger = tmp_path / "mixed_bounds.jsonl"
    seen_configs: list[dict] = []

    def stacked_run(task: Task, cfg: dict) -> float:
        seen_configs.append(dict(cfg))
        score = 0.0
        if cfg.get("m01"):
            score += 0.5
        if cfg.get("m02"):
            score += 0.5
        return score

    g_01 = Gate(run=stacked_run, dev=tasks, draws=1, ledger_path=str(mixed_ledger))
    assert g_01.admit({}, Mutation(id="m01", patch={"m01": True}, scope="all")).verdict == Verdict.COMMIT

    g_02 = Gate(run=stacked_run, dev=tasks, draws=1, bounds=(0.0, 2.0), ledger_path=str(mixed_ledger))
    assert g_02.admit({}, Mutation(id="m02", patch={"m02": True}, scope="all")).verdict == Verdict.COMMIT

    # Unfiltered audit fails fast on bounds mismatch
    with pytest.raises(InputError, match="artifact_ids"):
        g_02.audit({})

    # Filtered audit on a fresh Gate checks only m02's bounds (0:2) while STILL keeping m01 in the deployment stack!
    g_02_aud = Gate(run=stacked_run, dev=tasks, draws=1, bounds=(0.0, 2.0), ledger_path=str(mixed_ledger))
    seen_configs.clear()
    d_m02 = g_02_aud.audit({}, artifact_ids=["m02"])
    assert len(d_m02) == 1
    assert d_m02[0].artifact_id == "m02"
    assert d_m02[0].detail["status"] == "kept"
    assert any(c.get("m01") and c.get("m02") for c in seen_configs)
    assert any(c.get("m01") and not c.get("m02") for c in seen_configs)


def test_pr9_round4_filtered_audit_orphan_only_and_empty_ledger_artifact_error(tmp_path: Path):
    """Verify the 2 round-4 PR #9 findings:
    1) Filtered Gate.audit revokes orphaned dependents of a revoked artifact,
       but does NOT revoke unrelated conflicting pairs outside the selection.
    2) CLI `audit --artifact ID` on an empty ledger exits 2 instead of 0.
    """
    dev = [Task(id=f"d{i}", tags={}) for i in range(24)]
    probe = [Task(id=f"p{i}", tags={}) for i in range(24)]
    ledger = tmp_path / "filt_orphan.jsonl"

    # During admission: A, dep_a (partner=A), B, C are all beneficial and non-conflicting
    def good_run(task: Task, cfg: dict) -> float:
        s = 0.1
        if cfg.get("a"):
            s += 0.3
        if cfg.get("dep_a"):
            s += 0.2
        if cfg.get("b"):
            s += 0.2
        if cfg.get("c"):
            s += 0.2
        return min(1.0, s)

    g = Gate(run=good_run, dev=dev, probe=probe, draws=1, ledger_path=str(ledger))
    assert g.admit({}, Mutation(id="A", patch={"a": True}, scope="all")).verdict == Verdict.COMMIT
    assert g.admit({}, Mutation(id="dep_a", patch={"dep_a": True}, scope="all", partner="A")).verdict == Verdict.COMMIT
    assert g.admit({}, Mutation(id="B", patch={"b": True}, scope="all")).verdict == Verdict.COMMIT
    assert g.admit({}, Mutation(id="C", patch={"c": True}, scope="all")).verdict == Verdict.COMMIT

    # After drift: A is harmful, AND B+C now cancel each other out on probe!
    def drifted_run(task: Task, cfg: dict) -> float:
        if cfg.get("b") and cfg.get("c") and task.id.startswith("p"):
            return 0.0  # severe B+C cancellation on probe
        s = 0.5
        if cfg.get("a"):
            s -= 0.4  # A regresses strongly
        if cfg.get("b"):
            s += 0.25
        if cfg.get("c"):
            s += 0.25
        return max(0.0, min(1.0, s))

    g_aud = Gate(run=drifted_run, dev=dev, probe=probe, draws=1, ledger_path=str(ledger))
    decs = g_aud.audit({}, artifact_ids=["A"])
    revoked_ids = {d.artifact_id for d in decs if d.detail.get("status") == "revoked"}
    # A is revoked for drift harm, and dep_a is revoked as an orphan because partner A left;
    # unselected B and C must NOT be revoked during a filtered audit of [A]!
    assert "A" in revoked_ids
    assert "dep_a" in revoked_ids
    assert "B" not in revoked_ids
    assert "C" not in revoked_ids
    remaining = {m.id for m in g_aud.committed}
    assert {"B", "C"}.issubset(remaining)

    # Now also test selecting a conflicting pair [A, B, C] alongside an UNSELECTED conflicting pair (D, E):
    ledger2 = tmp_path / "filt_pair.jsonl"

    def good_run2(task: Task, cfg: dict) -> float:
        s = 0.05
        for k in ("a", "b", "c", "d", "e"):
            if cfg.get(k):
                s += 0.18
        return min(1.0, s)

    g2 = Gate(run=good_run2, dev=dev, probe=probe, draws=1, ledger_path=str(ledger2))
    for mid, key in (("A", "a"), ("B", "b"), ("C", "c"), ("D", "d"), ("E", "e")):
        assert g2.admit({}, Mutation(id=mid, patch={key: True}, scope="all")).verdict == Verdict.COMMIT

    def drifted_run2(task: Task, cfg: dict) -> float:
        s = 0.5
        if cfg.get("a"):
            s -= 0.4
        for k in ("b", "c", "d", "e"):
            if cfg.get(k):
                s += 0.12
        if task.id.startswith("p"):
            if cfg.get("b") and cfg.get("c"):
                s -= 0.45
            if cfg.get("d") and cfg.get("e"):
                s -= 0.45
        return max(0.0, min(1.0, s))

    g2_aud = Gate(run=drifted_run2, dev=dev, probe=probe, draws=1, ledger_path=str(ledger2))
    decs2 = g2_aud.audit({}, artifact_ids=["A", "B", "C"])
    rev_decs2 = [d for d in decs2 if d.detail.get("status") == "revoked"]
    rev2 = {d.artifact_id for d in rev_decs2}
    # Selected A (drift harm) and selected conflicting pair (B, C) are revoked;
    # every revocation decision carries state_after == "revoked";
    # unselected conflicting pair (D, E) remains untouched!
    assert {"A", "B", "C"}.issubset(rev2)
    assert all(d.detail.get("state_after") == "revoked" for d in rev_decs2)
    assert "D" not in rev2
    assert "E" not in rev2
    assert {"D", "E"}.issubset({m.id for m in g2_aud.committed})

    # Also verify immediate orphan cleanup after a pairwise conflict prevents an orphan from
    # later conflicting with and revoking an innocent selected artifact F!
    ledger3 = tmp_path / "orphan_immediate.jsonl"

    def good_run3(task: Task, cfg: dict) -> float:
        s = 0.05
        for k in ("a", "b", "c", "dep_b", "f"):
            if cfg.get(k):
                s += 0.18
        return min(1.0, s)

    g3 = Gate(run=good_run3, dev=dev, probe=probe, draws=1, ledger_path=str(ledger3))
    assert g3.admit({}, Mutation(id="A", patch={"a": True}, scope="all")).verdict == Verdict.COMMIT
    assert g3.admit({}, Mutation(id="B", patch={"b": True}, scope="all")).verdict == Verdict.COMMIT
    assert g3.admit({}, Mutation(id="C", patch={"c": True}, scope="all")).verdict == Verdict.COMMIT
    assert g3.admit({}, Mutation(id="dep_b", patch={"dep_b": True}, scope="all", partner="B")).verdict == Verdict.COMMIT
    assert g3.admit({}, Mutation(id="F", patch={"f": True}, scope="all")).verdict == Verdict.COMMIT

    def drifted_run3(task: Task, cfg: dict) -> float:
        s = 0.5
        if cfg.get("a"):
            s -= 0.4
        for k in ("b", "c", "dep_b", "f"):
            if cfg.get(k):
                s += 0.12
        if task.id.startswith("p"):
            if cfg.get("b") and cfg.get("c"):
                s -= 0.45
            if cfg.get("dep_b") and cfg.get("f"):
                s -= 0.45
        return max(0.0, min(1.0, s))

    g3_aud = Gate(run=drifted_run3, dev=dev, probe=probe, draws=1, ledger_path=str(ledger3))
    decs3 = g3_aud.audit({}, artifact_ids=["A", "B", "C", "dep_b", "F"])
    rev3 = {d.artifact_id for d in decs3 if d.detail.get("status") == "revoked"}
    # A revoked for drift, B+C revoked for conflict, dep_b immediately revoked as orphan of B ->
    # so dep_b never gets paired with F, leaving innocent F committed!
    assert {"A", "B", "C", "dep_b"}.issubset(rev3)
    assert "F" not in rev3
    assert [m.id for m in g3_aud.committed] == ["F"]

    # CLI `audit --artifact missing-id` on an empty ledger MUST exit 2 (input error), not 0!
    empty_ledger = tmp_path / "empty.jsonl"
    empty_ledger.write_text("", encoding="utf-8")
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text("{}\n", encoding="utf-8")
    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text("\n".join(json.dumps({"id": f"t{i}", "tags": {}}) for i in range(10)) + "\n", encoding="utf-8")
    runner = tmp_path / "r.py"
    runner.write_text("def run(task, cfg): return 1.0\n", encoding="utf-8")
    rc = main(
        [
            "audit",
            "--config",
            str(cfg_file),
            "--tasks",
            str(tasks_file),
            "--run",
            f"{runner}:run",
            "--ledger",
            str(empty_ledger),
            "--artifact",
            "release-a",
            "--json",
        ]
    )
    assert rc == 2


def test_pr9_partially_tagged_audit_panel_rejects_missing_scope_fields(tmp_path: Path):
    """Partially tagged audit logs must fail closed when scope depends on a missing tag."""
    from gateadapt.ledger import committed_from_ledger
    from gateadapt.scope import missing_fields_for_eval
    from gateadapt.scope import parse as parse_scope

    ledger = tmp_path / "neg_scoped.jsonl"
    tasks_file = tmp_path / "tasks.jsonl"
    b_dev = tmp_path / "b_dev.jsonl"
    c_dev = tmp_path / "c_dev.jsonl"
    b_aud = tmp_path / "b_aud.jsonl"
    c_aud = tmp_path / "c_aud.jsonl"

    tasks = [
        {"id": f"r{i}", "tags": {"type": "refusal"}} for i in range(20)
    ] + [
        {"id": f"o{i}", "tags": {"type": "other"}} for i in range(25)
    ]
    tasks_file.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    b_dev.write_text(
        "\n".join(
            json.dumps({"id": t["id"], "scores": {"acc": 0.0 if t["id"].startswith("r") else 0.5, "faith": 1.0}})
            for t in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    c_dev.write_text(
        "\n".join(
            json.dumps({"id": t["id"], "scores": {"acc": 1.0 if t["id"].startswith("r") else 0.5, "faith": 1.0}})
            for t in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    d_commit = compare_runs(
        b_dev,
        c_dev,
        tasks=tasks_file,
        scope='tags.type != "other"',
        metrics=["acc:superiority", "faith:non-inferior:0.20"],
        artifact_id="neg-scoped-mm",
        ledger_path=ledger,
    )
    assert d_commit.verdict == Verdict.COMMIT

    # Audit panel: in-scope refusal tasks stay healthy (1 -> 1), while 25 out-of-scope
    # tasks regress (1 -> 0) and omit `type` tags from the audit export.
    b_aud.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": t["id"],
                    "scores": {"acc": 1.0, "faith": 1.0},
                    **({"tags": {"type": "refusal"}} if t["id"].startswith("r") else {}),
                }
            )
            for t in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    c_aud.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": t["id"],
                    "scores": {"acc": 1.0 if t["id"].startswith("r") else 0.0, "faith": 1.0},
                    **({"tags": {"type": "refusal"}} if t["id"].startswith("r") else {}),
                }
            )
            for t in tasks
        )
        + "\n",
        encoding="utf-8",
    )

    # Without complete task metadata, audit must fail closed naming affected IDs and MUST NOT revoke.
    with pytest.raises(InputError, match=r"missing or incompatible required scope field.*'tags\.type'.*'o0'"):
        audit_multi_metric_runs(ledger, "neg-scoped-mm", b_aud, c_aud)
    assert [m.id for m in committed_from_ledger(ledger)] == ["neg-scoped-mm"]

    # With complete task metadata supplied via tasks=, out-of-scope rows are excluded and artifact stays committed.
    d_aud = audit_multi_metric_runs(ledger, "neg-scoped-mm", b_aud, c_aud, tasks=tasks_file)
    assert d_aud.verdict == Verdict.COMMIT
    assert d_aud.detail["n"] == 20
    assert [m.id for m in committed_from_ledger(ledger)] == ["neg-scoped-mm"]

    # Compound predicates: short-circuited missing fields do not block evaluation, dependent ones do.
    and_ast = parse_scope('and(tags.domain == "acme", tags.type != "other")')
    assert missing_fields_for_eval(and_ast, {"tags": {"domain": "other"}}) == []
    assert missing_fields_for_eval(and_ast, {"tags": {"domain": "acme"}}) == ["tags.type"]
    not_ast = parse_scope('not(tags.type == "other")')
    assert missing_fields_for_eval(not_ast, {"tags": {}}) == ["tags.type"]


def test_expert_blocker1_elond_merge_recomputes_e_threshold_and_winning_metrics(tmp_path: Path):
    """e-LOND ledger merge must recompute e_threshold, per-metric passed, and winning_metrics."""
    ledger = tmp_path / "elond_merge.jsonl"
    frag_dir = tmp_path / "frags"
    frag_dir.mkdir()

    # On n=50 binary tasks: 9 wins gives E = 121.80 (clears step-1 cutoff 45.72,
    # FAILS step-2 cutoff 138.58); 12 wins gives E = 822.28 (clears 2 * 138.58 = 277.16);
    # 10 wins gives E = 228.93 (mean (228.93 + 121.80)/2 = 175.37 clears 138.58,
    # but 228.93 fails 2 * 138.58 -> composite_mean_only = True, winning_metrics = []).
    r_null = _make_pair([0.0] * 50, [0.0] * 50, prefix="n")
    r_strong = _make_pair([0.0] * 50, [1.0 if i < 12 else 0.0 for i in range(50)], prefix="m")
    r_weak = _make_pair([0.0] * 50, [1.0 if i < 9 else 0.0 for i in range(50)], prefix="m")

    policy_arg = "holm"
    # Fragment 1: abstains at step 1 -> advances step to 2 (|R| = 0, cutoff jumps 45.72 -> 138.58)
    frag1: dict = {}
    d1 = evaluate_multi_metric(
        {"strong": r_null, "weak": r_null},
        ["strong:superiority", "weak:superiority"],
        metric_policy=policy_arg,
        multiplicity="e_lond",
        alpha=0.05,
        artifact_id="pr-abstain",
        family="elond-holm-fam",
        ledger_path=ledger,
        ledger_read_only=True,
        fragment_out=frag1,
    )
    assert d1.verdict == Verdict.ABSTAIN_WITH_RECORD
    frag1["pr_number"] = 1
    f1 = frag_dir / "f1.json"
    write_fragment(f1, frag1)

    # Fragment 2: evaluated concurrently at step 1 -> BOTH strong and weak pass step-1 e-Holm (cutoff ~45.72)
    frag2: dict = {}
    d2 = evaluate_multi_metric(
        {"strong": r_strong, "weak": r_weak},
        ["strong:superiority", "weak:superiority"],
        metric_policy=policy_arg,
        multiplicity="e_lond",
        alpha=0.05,
        artifact_id="pr-mixed-wins",
        family="elond-holm-fam",
        ledger_path=ledger,
        ledger_read_only=True,
        fragment_out=frag2,
    )
    assert d2.verdict == Verdict.COMMIT
    assert d2.detail["winning_metrics"] == ["strong", "weak"]
    assert d2.detail["e_threshold"] < 50.0
    m2_before = {m["name"]: m for m in d2.detail["metrics"]}
    assert m2_before["weak"]["passed"] is True
    frag2["pr_number"] = 2
    f2 = frag_dir / "f2.json"
    write_fragment(f2, frag2)

    res = merge_fragments(ledger, [f1, f2])
    assert len(res["merged"]) == 2
    assert len(res["refused"]) == 0

    events = read_ledger(ledger)
    v2 = [ev for ev in events if ev.get("event") == "verdict" and ev["artifact"]["id"] == "pr-mixed-wins"][-1]
    det = v2["detail"]
    m2_after = {m["name"]: m for m in det["metrics"]}
    # Step-2 cutoff is ~138.58; composite mean still clears, strong clears 2*138.58, weak FAILS 138.58
    assert det["e_threshold"] > 130.0
    assert det["fdr_step"]["e_threshold"] == det["e_threshold"]
    assert m2_after["strong"]["passed"] is True
    assert m2_after["strong"]["e_threshold"] > 260.0
    assert m2_after["weak"]["passed"] is False
    assert m2_after["weak"]["e_threshold"] > 130.0
    assert det["winning_metrics"] == ["strong"]
    assert "ci_fragment" in m2_after["strong"]

    # Also verify mean-only transition on merge: when neither metric clears 2*cutoff_merged
    # individually, winning_metrics becomes [] and composite_mean_only becomes True.
    ledger2 = tmp_path / "elond_mean_only.jsonl"
    frag_dir2 = tmp_path / "frags2"
    frag_dir2.mkdir()
    r_mid = _make_pair([0.0] * 50, [1.0 if i < 10 else 0.0 for i in range(50)], prefix="m")
    f_a: dict = {}
    evaluate_multi_metric(
        {"m1": r_null, "m2": r_null},
        ["m1:superiority", "m2:superiority"],
        metric_policy=policy_arg,
        multiplicity="e_lond",
        alpha=0.05,
        artifact_id="pr-a",
        family="elond-mean-fam",
        ledger_path=ledger2,
        ledger_read_only=True,
        fragment_out=f_a,
    )
    f_a["pr_number"] = 1
    fa_p = frag_dir2 / "fa.json"
    write_fragment(fa_p, f_a)
    f_b: dict = {}
    d_b = evaluate_multi_metric(
        {"m1": r_mid, "m2": r_weak},
        ["m1:superiority", "m2:superiority"],
        metric_policy=policy_arg,
        multiplicity="e_lond",
        alpha=0.05,
        artifact_id="pr-b",
        family="elond-mean-fam",
        ledger_path=ledger2,
        ledger_read_only=True,
        fragment_out=f_b,
    )
    assert d_b.verdict == Verdict.COMMIT
    assert d_b.detail["winning_metrics"] == ["m1", "m2"]
    f_b["pr_number"] = 2
    fb_p = frag_dir2 / "fb.json"
    write_fragment(fb_p, f_b)
    res2 = merge_fragments(ledger2, [fa_p, fb_p])
    assert len(res2["merged"]) == 2
    ev_b = [ev for ev in read_ledger(ledger2) if ev.get("event") == "verdict" and ev["artifact"]["id"] == "pr-b"][-1]
    mb_after = {m["name"]: m for m in ev_b["detail"]["metrics"]}
    assert ev_b["detail"]["winning_metrics"] == []
    assert ev_b["detail"]["composite_mean_only"] is True
    assert mb_after["m1"]["passed"] is False
    assert mb_after["m2"]["passed"] is False


def test_expert_blocker2_scoped_audit_excluded_row_with_dict_tag_does_not_crash(tmp_path: Path):
    """Excluded rows with missing tag + dict tag compared to int must not raise TypeError."""
    from gateadapt.scope import evaluate as eval_scope
    from gateadapt.scope import parse as parse_scope

    # Direct scope.evaluate safety on dict tag vs ordered int comparison
    ast = parse_scope('and(tags.kind == "retrieval", tags.context >= 4, tags.domain == "acme")')
    assert eval_scope(ast, {"tags": {"context": {"source": "chat"}, "domain": "other"}}) is False

    ledger = tmp_path / "dict_scope.jsonl"
    tasks_file = tmp_path / "tasks.jsonl"
    b_dev = tmp_path / "b_dev.jsonl"
    c_dev = tmp_path / "c_dev.jsonl"
    b_aud = tmp_path / "b_aud.jsonl"
    c_aud = tmp_path / "c_aud.jsonl"

    dev_tasks = [
        {"id": f"r{i}", "tags": {"kind": "retrieval", "context": 6, "domain": "acme"}} for i in range(20)
    ] + [
        {"id": f"o{i}", "tags": {"kind": "other", "context": 1, "domain": "other"}} for i in range(10)
    ]
    tasks_file.write_text("\n".join(json.dumps(t) for t in dev_tasks) + "\n", encoding="utf-8")
    b_dev.write_text(
        "\n".join(
            json.dumps({"id": t["id"], "scores": {"acc": 0.0 if t["id"].startswith("r") else 0.5, "faith": 1.0}})
            for t in dev_tasks
        )
        + "\n",
        encoding="utf-8",
    )
    c_dev.write_text(
        "\n".join(
            json.dumps({"id": t["id"], "scores": {"acc": 1.0 if t["id"].startswith("r") else 0.5, "faith": 1.0}})
            for t in dev_tasks
        )
        + "\n",
        encoding="utf-8",
    )
    d_commit = compare_runs(
        b_dev,
        c_dev,
        tasks=tasks_file,
        scope='and(tags.kind == "retrieval", tags.context >= 4, tags.domain == "acme")',
        metrics=["acc:superiority", "faith:non-inferior:0.20"],
        artifact_id="retrieval-mm",
        ledger_path=ledger,
    )
    assert d_commit.verdict == Verdict.COMMIT

    # Audit panel: 20 healthy in-scope tasks + 10 excluded tasks missing `kind`,
    # with dict `context: {"source": "chat"}` and `domain: "other"` (regressing scores).
    aud_rows_b = [
        {"id": f"r{i}", "scores": {"acc": 1.0, "faith": 1.0}, "tags": {"kind": "retrieval", "context": 6, "domain": "acme"}}
        for i in range(20)
    ] + [
        {"id": f"x{i}", "scores": {"acc": 1.0, "faith": 1.0}, "tags": {"context": {"source": "chat"}, "domain": "other"}}
        for i in range(10)
    ]
    aud_rows_c = [
        {"id": f"r{i}", "scores": {"acc": 1.0, "faith": 1.0}, "tags": {"kind": "retrieval", "context": 6, "domain": "acme"}}
        for i in range(20)
    ] + [
        {"id": f"x{i}", "scores": {"acc": 0.0, "faith": 0.0}, "tags": {"context": {"source": "chat"}, "domain": "other"}}
        for i in range(10)
    ]
    b_aud.write_text("\n".join(json.dumps(r) for r in aud_rows_b) + "\n", encoding="utf-8")
    c_aud.write_text("\n".join(json.dumps(r) for r in aud_rows_c) + "\n", encoding="utf-8")

    # Must NOT raise TypeError; excluded rows are ignored and healthy artifact stays committed.
    d_aud = audit_multi_metric_runs(ledger, "retrieval-mm", b_aud, c_aud)
    assert d_aud.verdict == Verdict.COMMIT
    assert d_aud.detail["n"] == 20

    # When incompatible dict metadata prevents deciding (other siblings are True), fail closed with InputError.
    aud_rows_b[-1]["tags"] = {"kind": "retrieval", "context": {"source": "chat"}, "domain": "acme"}
    aud_rows_c[-1]["tags"] = {"kind": "retrieval", "context": {"source": "chat"}, "domain": "acme"}
    b_aud.write_text("\n".join(json.dumps(r) for r in aud_rows_b) + "\n", encoding="utf-8")
    c_aud.write_text("\n".join(json.dumps(r) for r in aud_rows_c) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match=r"missing or incompatible required scope field.*'tags\.context'.*'x9'"):
        audit_multi_metric_runs(ledger, "retrieval-mm", b_aud, c_aud)


def test_expert_small_fixes_ci95_exact_and_junit_skipped_duplicate(tmp_path: Path):
    """ci95 is omitted at alpha=0.0500008, and JUnit pass+skipped duplicate fails without --trials."""
    b_f = tmp_path / "b.jsonl"
    c_f = tmp_path / "c.jsonl"
    b_f.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 0.0}) for i in range(20)) + "\n", encoding="utf-8")
    c_f.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 1.0}) for i in range(20)) + "\n", encoding="utf-8")

    d_exact = compare_runs(b_f, c_f, alpha=0.05)
    assert "ci95" in d_exact.detail

    d_near = compare_runs(b_f, c_f, alpha=0.0500008)
    assert "ci95" not in d_near.detail

    # JUnit pass + skipped duplicate with same classname::name must raise InputError unless --trials
    xml_dup = tmp_path / "dup_skip.xml"
    xml_dup.write_text(
        '<?xml version="1.0"?>\n<testsuite name="pytest">\n'
        '  <testcase classname="t" name="c0" />\n'
        '  <testcase classname="t" name="c0"><skipped message="rerun" /></testcase>\n'
        "</testsuite>\n",
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="duplicate JUnit testcase"):
        load_eval_run(xml_dup, fmt="junit", junit_trials=False)
    # With junit_trials=True, duplicate is allowed and skipped entry is dropped
    rows = load_eval_run(xml_dup, fmt="junit", junit_trials=True)
    assert list(rows.keys()) == ["t::c0"]
    assert rows["t::c0"].score == 1.0


def test_expert_round2_writable_multimetric_cli_and_ci_fragment_rendering(tmp_path: Path, capsys):
    """Writable-ledger multi-metric commits under e-LOND and SAFFRON must render cleanly in text & Markdown."""
    from gateadapt.cli import _print_verdict
    from gateadapt.ledger import apply_merged_fdr_step_to_detail
    from gateadapt.models import Decision

    b_f = tmp_path / "b.jsonl"
    c_f = tmp_path / "c.jsonl"
    b_f.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "scores": {"acc": 0.0, "faith": 1.0}}) for i in range(40)) + "\n",
        encoding="utf-8",
    )
    c_f.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "scores": {"acc": 1.0, "faith": 1.0}}) for i in range(40)) + "\n",
        encoding="utf-8",
    )

    for mult in ("e-lond", "saffron"):
        for flag in ([], ["--markdown"]):
            ledger = tmp_path / f"led_{mult}_{'md' if flag else 'txt'}.jsonl"
            rc = main(
                [
                    "compare",
                    str(b_f),
                    str(c_f),
                    "--metric",
                    "acc:superiority",
                    "--metric",
                    "faith:non-inferior:0.25",
                    "--multiplicity",
                    mult,
                    "--family",
                    "cli-fam",
                    "--ledger",
                    str(ledger),
                    *flag,
                ]
            )
            out = capsys.readouterr().out
            assert rc == 0, f"{mult} {flag} failed: {out}"
            assert "commit" in out.lower()
            # Valid CI must be preserved on unchanged fresh-ledger step (never moved to ci_fragment)
            evs = [ev for ev in read_ledger(ledger) if ev.get("event") == "verdict"]
            assert len(evs) == 1
            for m in evs[0]["detail"]["metrics"]:
                assert "ci" in m
                assert "ci_fragment" not in m

    # When alpha genuinely changes on merge, both text and Markdown renderers must handle ci_fragment safely.
    stale_det = {
        "mode": "multi_metric",
        "metric_policy": "iut",
        "multiplicity": "e_lond",
        "region_n": 40,
        "dev_n": 40,
        "alpha": 0.021875,
        "harm_alpha": 0.010937,
        "p": 0.001,
        "e": 500.0,
        "e_threshold": 45.715308,
        "metrics": [
            {
                "name": "acc",
                "mode": "superiority",
                "diff": 0.5,
                "p": 0.001,
                "e": 500.0,
                "e_threshold": 45.715308,
                "alpha_threshold": 0.021875,
                "ci": [0.3, 0.7],
                "ci_level": 0.978125,
                "wins": 20,
                "losses": 0,
                "passed": True,
                "rejected": False,
            }
        ],
        "winning_metrics": ["acc"],
        "blocking_metrics": [],
        "rejected_metrics": [],
    }
    rewritten = apply_merged_fdr_step_to_detail(
        stale_det,
        {
            "algorithm": "e_lond",
            "target_alpha": 0.05,
            "alpha": 0.0072159,
            "alpha_fragment": 0.0218745,
            "step": 2,
            "fdr_hat": 0.05,
            "discoveries": 1,
            "discovered": True,
            "metric_e": {"acc": 500.0},
        },
    )
    assert "ci_fragment" in rewritten["metrics"][0]
    assert "ci" not in rewritten["metrics"][0]
    # harm_alpha must stay preserved from the original evaluation (not overwritten on merge)
    assert rewritten["harm_alpha"] == 0.010937
    d_stale = Decision(artifact_id="merged-stale", verdict=Verdict.COMMIT, detail=rewritten)
    _print_verdict(d_stale)
    txt_out = capsys.readouterr().out
    assert "fragment CI" in txt_out
    md_out = format_markdown([d_stale])
    assert "(fragment)" in md_out


def test_expert_round2_full_precision_replay_and_negated_object_scope(tmp_path: Path):
    """Full-precision e/p replay avoids 6-decimal boundary flips, and not(tags.context >= 4) ignores dict tags."""
    from gateadapt.ledger import apply_merged_fdr_step_to_detail
    from gateadapt.scope import evaluate as eval_scope
    from gateadapt.scope import parse as parse_scope

    # 1) e-LOND boundary: exact E = 121.79554691 vs cutoff 121.79554696 (rounded display 121.795547 would wrongly pass)
    elond_cutoff = 121.79554696
    elond_alpha = 1.0 / elond_cutoff
    elond_det = {
        "mode": "multi_metric",
        "metric_policy": "holm",
        "multiplicity": "e_lond",
        "alpha": 0.021875,
        "harm_alpha": 0.010937,
        "metrics": [
            {"name": "strong", "mode": "superiority", "e": 900.0, "passed": True, "rejected": False},
            {"name": "edge", "mode": "superiority", "e": 121.795547, "passed": True, "rejected": False},
        ],
        "winning_metrics": ["strong", "edge"],
        "blocking_metrics": [],
        "rejected_metrics": [],
    }
    elond_after = apply_merged_fdr_step_to_detail(
        elond_det,
        {
            "algorithm": "e_lond",
            "target_alpha": 0.05,
            "alpha": elond_alpha,
            "alpha_fragment": 0.0218745,
            "step": 2,
            "fdr_hat": 0.05,
            "discoveries": 1,
            "discovered": True,
            "metric_e": {"strong": 900.0, "edge": 121.79554691},
        },
    )
    by_nm_e = {m["name"]: m for m in elond_after["metrics"]}
    assert by_nm_e["strong"]["passed"] is True
    assert by_nm_e["edge"]["passed"] is False
    assert elond_after["winning_metrics"] == ["strong"]

    # 2) SAFFRON boundary: exact p = 0.00010259635179423315 < alpha = 0.00010260967537513706
    # (rounded display 0.000103 would wrongly fail and mark the metric blocking on a commit)
    saffron_alpha = 0.00010260967537513706
    saffron_p = 0.00010259635179423315
    saffron_det = {
        "mode": "multi_metric",
        "metric_policy": "iut",
        "multiplicity": "saffron",
        "alpha": 0.005469,
        "harm_alpha": 0.005469,
        "metrics": [
            {"name": "acc", "mode": "superiority", "p": round(saffron_p, 6), "p_effective": round(saffron_p, 6), "passed": True, "rejected": False},
        ],
        "winning_metrics": ["acc"],
        "blocking_metrics": [],
        "rejected_metrics": [],
    }
    saffron_after = apply_merged_fdr_step_to_detail(
        saffron_det,
        {
            "algorithm": "saffron",
            "target_alpha": 0.05,
            "alpha": saffron_alpha,
            "alpha_fragment": 0.005469,
            "step": 12,
            "fdr_hat": 0.05,
            "discoveries": 1,
            "discovered": True,
            "metric_p_effective": {"acc": saffron_p},
        },
    )
    assert saffron_after["metrics"][0]["passed"] is True
    assert saffron_after["blocking_metrics"] == []
    assert saffron_after["winning_metrics"] == ["acc"]

    # 3) Negated ordered scope not(tags.context >= 4) must NOT match object-valued context tags
    ast_not = parse_scope("not(tags.context >= 4)")
    assert eval_scope(ast_not, {"tags": {"context": {"source": "chat"}}}) is False
    assert eval_scope(ast_not, {"tags": {"context": 6}}) is False
    assert eval_scope(ast_not, {"tags": {"context": 2}}) is True

    b_f = tmp_path / "b_neg.jsonl"
    c_f = tmp_path / "c_neg.jsonl"
    rows_b = [{"id": "n0", "scores": {"acc": 0.0}, "tags": {"context": 6}}] + [
        {"id": f"obj{i}", "scores": {"acc": 0.0}, "tags": {"context": {"source": "chat"}}}
        for i in range(20)
    ]
    rows_c = [{"id": "n0", "scores": {"acc": 1.0}, "tags": {"context": 6}}] + [
        {"id": f"obj{i}", "scores": {"acc": 1.0}, "tags": {"context": {"source": "chat"}}}
        for i in range(20)
    ]
    b_f.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")
    c_f.write_text("\n".join(json.dumps(r) for r in rows_c) + "\n", encoding="utf-8")
    d_neg = compare_runs(
        b_f,
        c_f,
        scope="not(tags.context >= 4)",
        metrics=["acc:superiority"],
    )
    assert d_neg.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d_neg.detail["region_n"] == 0


def test_expert_round3_saffron_tie_refused_and_legacy_holm_p_adjusted_preserved(tmp_path: Path):
    """SAFFRON replay requires strict p < alpha_now at exact ties, and older fragments keep p_adjusted."""
    from gateadapt.ledger import (
        apply_merged_fdr_step_to_detail,
        validate_and_apply_fdr_steps,
    )
    from gateadapt.multiplicity import SAFFRON, _gamma

    # 1) Exact tie: p == alpha_now == 1/256 (0.00390625)
    # Pick target_alpha so SAFFRON step 2 (after 1 non-candidate p=1.0) yields exact alpha_now = 1/256.
    # Step 2 alpha = (0.25 * target_alpha) * (_GAMMA_C / 2**1.6)

    tie_p = 1.0 / 256.0  # 0.00390625 (exact binary sign-flip p-value for 9 wins, 0 losses)
    target_alpha = tie_p / (0.25 * _gamma(2))
    assert 0.0 < target_alpha < 1.0

    pool = SAFFRON(alpha=target_alpha)
    pool.observe(1.0, discovered=False)
    alpha_step2 = pool.peek_alpha()
    assert alpha_step2 == pytest.approx(tie_p, rel=0.0, abs=1e-15)
    # Force exact IEEE equality at the tie
    exact_tie_p = alpha_step2

    ok, info = validate_and_apply_fdr_steps(
        pool,
        target_alpha,
        [
            {
                "event": "fdr_step",
                "family": "tie-fam",
                "algorithm": "saffron",
                "target_alpha": target_alpha,
                "alpha": target_alpha * 0.25 * _gamma(1),
                "p": exact_tie_p,
                "discovered": True,
                "scope_corrected": False,
            }
        ],
    )
    assert ok is False
    assert info["reason"] == "fdr_level_changed"
    assert pool.discoveries == 0

    # End-to-end reproduction with real evaluate_multi_metric:
    # 9 wins, 0 losses, 11 ties -> exact sign-test p = 2 * 2^-9 = 1/256 = 0.00390625 == alpha_step2.
    ledger = tmp_path / "tie_ledger.jsonl"
    f1_p = tmp_path / "f1.json"
    f2_p = tmp_path / "f2.json"
    r_null = _make_pair([0.0] * 20, [0.0] * 20, prefix="t")
    r_tie = _make_pair([0.0] * 20, [1.0 if i < 9 else 0.0 for i in range(20)], prefix="t")

    frag1: dict = {}
    d_null = evaluate_multi_metric(
        {"acc": r_null},
        ["acc:superiority"],
        metric_policy="iut",
        multiplicity="saffron",
        alpha=target_alpha,
        artifact_id="pr-null",
        family="tie-fam",
        ledger_path=ledger,
        ledger_read_only=True,
        fragment_out=frag1,
    )
    assert d_null.verdict == Verdict.ABSTAIN_WITH_RECORD
    frag1["pr_number"] = 1
    write_fragment(f1_p, frag1)

    frag2: dict = {}
    d_tie_step1 = evaluate_multi_metric(
        {"acc": r_tie},
        ["acc:superiority"],
        metric_policy="iut",
        multiplicity="saffron",
        alpha=target_alpha,
        artifact_id="pr-tie",
        family="tie-fam",
        ledger_path=ledger,
        ledger_read_only=True,
        fragment_out=frag2,
    )
    assert d_tie_step1.verdict == Verdict.COMMIT
    frag2["pr_number"] = 2
    write_fragment(f2_p, frag2)

    mres = merge_fragments(ledger, [f1_p, f2_p])
    assert len(mres["merged"]) == 1
    assert len(mres["refused"]) == 1
    assert mres["refused"][0]["reason"] == "fdr_level_changed"

    # Fresh run at step 2 (after pr-null is merged) must likewise abstain with acc blocking
    d_tie_fresh_step2 = evaluate_multi_metric(
        {"acc": r_tie},
        ["acc:superiority"],
        metric_policy="iut",
        multiplicity="saffron",
        alpha=target_alpha,
        artifact_id="pr-tie-fresh",
        family="tie-fam",
        ledger_path=ledger,
        ledger_read_only=True,
    )
    assert d_tie_fresh_step2.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d_tie_fresh_step2.detail["blocking_metrics"] == ["acc"]

    # 2) Older SAFFRON Holm fragment without metric_p_effective preserves stored p_adjusted (0.000805, not 0.000804)
    legacy_det = {
        "mode": "multi_metric",
        "metric_policy": "holm",
        "multiplicity": "saffron",
        "alpha": 0.005469,
        "harm_alpha": 0.005469,
        "metrics": [
            {
                "name": "m1",
                "mode": "superiority",
                "p": 0.000402,
                "p_effective": 0.000402,
                "p_adjusted": 0.000805,
                "holm_rank": 1,
                "passed": True,
                "rejected": False,
            },
            {
                "name": "m2",
                "mode": "superiority",
                "p": 0.01,
                "p_effective": 0.01,
                "p_adjusted": 0.01,
                "holm_rank": 2,
                "passed": False,
                "rejected": False,
            },
        ],
        "winning_metrics": ["m1"],
        "blocking_metrics": [],
        "rejected_metrics": [],
    }
    legacy_after = apply_merged_fdr_step_to_detail(
        legacy_det,
        {
            "algorithm": "saffron",
            "target_alpha": 0.05,
            "alpha": 0.0018,
            "alpha_fragment": 0.005469,
            "step": 2,
            "fdr_hat": 0.05,
            "discoveries": 1,
            "discovered": True,
            # Intentionally NO metric_p_effective (older fragment)
        },
    )
    by_nm = {m["name"]: m for m in legacy_after["metrics"]}
    assert by_nm["m1"]["p_adjusted"] == 0.000805
    assert by_nm["m1"]["holm_rank"] == 1
    assert by_nm["m1"]["passed"] is True
    assert by_nm["m2"]["p_adjusted"] == 0.01
    assert by_nm["m2"]["holm_rank"] == 2
    assert by_nm["m2"]["passed"] is False







