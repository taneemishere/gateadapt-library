"""Tests for v0.11.0: multi-metric gating (IUT + Holm-Bonferroni + Logan-Tamhane hybrid),
ledger policy persistence & multi-metric audit, SAFFRON composition, fast sign_flip, and EROFS cache.
"""

from __future__ import annotations

import errno
import json
import random
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import pytest

from gateadapt import (
    Gate,
    Guardrails,
    MetricSpec,
    Task,
    Verdict,
    audit_multi_metric,
    committed_from_ledger,
    compare_runs,
    eval_pair,
    eval_pair_trials,
    evaluate_multi_metric,
    format_json,
    format_junit,
    format_markdown,
    merge_fragments,
    parse_metric_spec,
    read_ledger,
    sign_flip_ci,
    sign_flip_p,
    write_fragment,
)
from gateadapt.cache import EpisodeCache
from gateadapt.errors import InputError
from gateadapt.ledger import policies_from_ledger


def _make_pair(base_vals: list[float], cand_vals: list[float]):
    tasks = [Task(id=f"t{i}", tags={}) for i in range(len(base_vals))]
    return eval_pair(tasks, lambda t: (base_vals[int(t.id[1:])], cand_vals[int(t.id[1:])]))


# ---------------------------------------------------------------------------
# 1. Spec parsing & fail-closed policy resolution
# ---------------------------------------------------------------------------


def test_parse_metric_spec_and_policy_resolution():
    sp1 = parse_metric_spec("accuracy")
    assert sp1 == MetricSpec(name="accuracy", mode="superiority", margin=None)
    sp2 = parse_metric_spec("faithfulness:non-inferior:0.03")
    assert sp2 == MetricSpec(name="faithfulness", mode="non_inferior", margin=0.03)
    sp3 = parse_metric_spec("format:non_inferior:0.05")
    assert sp3 == MetricSpec(name="format", mode="non_inferior", margin=0.05)

    with pytest.raises(InputError):
        parse_metric_spec("accuracy:superiority:0.03")
    with pytest.raises(InputError):
        parse_metric_spec("faithfulness:non-inferior")
    with pytest.raises(InputError):
        parse_metric_spec("faithfulness:non-inferior:1.5")
    with pytest.raises(InputError):
        parse_metric_spec("faithfulness:bogus")

    # 2 superiority metrics without --metric-policy must fail closed
    r = _make_pair([0.0] * 12, [1.0] * 12)
    with pytest.raises(InputError, match="ambiguous multi-metric policy"):
        evaluate_multi_metric({"a": r, "b": r}, ["a:superiority", "b:superiority"])

    # Holm with 0 superiority metrics must fail closed
    with pytest.raises(InputError, match="requires at least one superiority metric"):
        evaluate_multi_metric(
            {"a": r, "b": r},
            ["a:non-inferior:0.05", "b:non-inferior:0.05"],
            metric_policy="holm",
        )

    # ADDIS rejected cleanly
    with pytest.raises(InputError, match="addis"):
        evaluate_multi_metric({"a": r}, ["a:superiority"], multiplicity="addis")


# ---------------------------------------------------------------------------
# 2. Conjunctive IUT (full alpha per metric, ZERO Bonferroni penalty)
# ---------------------------------------------------------------------------


def test_iut_primary_superiority_plus_secondary_ni_full_alpha():
    # Binary sign test: 10 wins / 2 losses -> exact two-sided p = 0.038574...
    # This is < 0.05 (passes full alpha under IUT) and > 0.025 (would FAIL Bonferroni!).
    n = 120
    acc_base = [0.0] * 10 + [1.0] * 2 + [1.0] * (n - 12)
    acc_cand = [1.0] * 10 + [0.0] * 2 + [1.0] * (n - 12)
    # Secondary NI metric: 0 losses out of 120 binary tasks -> p_ni = (1 - 0.05)^120 = 0.0021 < 0.025
    faith_base = [1.0] * n
    faith_cand = [1.0] * n

    res_acc = _make_pair(acc_base, acc_cand)
    assert 0.025 < res_acc.p < 0.05

    d = evaluate_multi_metric(
        {"accuracy": res_acc, "faithfulness": _make_pair(faith_base, faith_cand)},
        ["accuracy:superiority", "faithfulness:non-inferior:0.05"],
        alpha=0.05,
        wealth=0.20,
        looks=4,  # look_alpha = 0.05
    )
    assert d.verdict == Verdict.COMMIT
    assert d.detail["metric_policy"] == "iut"
    assert d.detail["alpha"] == pytest.approx(0.05)
    assert d.detail["winning_metrics"] == ["accuracy", "faithfulness"]
    assert d.detail["blocking_metrics"] == []


def test_iut_blocks_when_secondary_ni_fails_or_primary_fails():
    # Primary wins strongly, secondary NI is infeasible at n=20 for margin=0.02
    n = 20
    acc = _make_pair([0.0] * 12 + [1.0] * 8, [1.0] * 20)
    faith = _make_pair([0.8] * n, [0.8] * n)
    d1 = evaluate_multi_metric(
        {"accuracy": acc, "faithfulness": faith},
        ["accuracy:superiority", "faithfulness:non-inferior:0.02"],
        alpha=0.05,
        wealth=0.20,
        looks=4,
    )
    assert d1.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d1.detail["blocking_metrics"] == ["faithfulness"]
    faith_entry = next(m for m in d1.detail["metrics"] if m["name"] == "faithfulness")
    assert faith_entry["ni_feasibility"]["zero_diff_feasible"] is False

    # Primary flat, secondary NI passes (n=120) -> ABSTAIN blocked by primary
    n2 = 120
    flat_acc = _make_pair([0.5] * n2, [0.5] * n2)
    pass_faith = _make_pair([1.0] * n2, [1.0] * n2)
    d2 = evaluate_multi_metric(
        {"accuracy": flat_acc, "faithfulness": pass_faith},
        ["accuracy:superiority", "faithfulness:non-inferior:0.05"],
        alpha=0.05,
        wealth=0.20,
        looks=4,
    )
    assert d2.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d2.detail["blocking_metrics"] == ["accuracy"]


# ---------------------------------------------------------------------------
# 3. Hybrid Holm-Bonferroni (Logan & Tamhane 2008): divides by S only, never S+G
# ---------------------------------------------------------------------------


def test_hybrid_holm_divides_only_by_superiority_count():
    # S = 2 superiority metrics + G = 2 NI metrics, look_alpha = 0.05.
    # Holm threshold for rank 1 is 0.05 / 2 = 0.025 (NOT 0.05 / 4 = 0.0125!).
    # 7 wins / 0 losses -> exact sign test p = 2 / 128 = 0.015625 -> in (0.0125, 0.025)!
    n = 120
    m1 = _make_pair([0.0] * 7 + [1.0] * (n - 7), [1.0] * n)
    assert 0.0125 < m1.p < 0.025
    m2 = _make_pair([1.0] * n, [1.0] * n)  # null
    g1 = _make_pair([1.0] * n, [1.0] * n)  # passes NI at full alpha
    g2 = _make_pair([1.0] * n, [1.0] * n)  # passes NI at full alpha

    d = evaluate_multi_metric(
        {"m1": m1, "m2": m2, "g1": g1, "g2": g2},
        [
            "m1:superiority",
            "m2:superiority",
            "g1:non-inferior:0.05",
            "g2:non-inferior:0.05",
        ],
        metric_policy="holm",
        alpha=0.05,
        wealth=0.20,
        looks=4,
    )
    assert d.verdict == Verdict.COMMIT
    assert d.detail["winning_metrics"] == ["m1"]
    m1_ent = next(m for m in d.detail["metrics"] if m["name"] == "m1")
    g1_ent = next(m for m in d.detail["metrics"] if m["name"] == "g1")
    assert m1_ent["alpha_threshold"] == pytest.approx(0.025)
    assert g1_ent["alpha_threshold"] == pytest.approx(0.025)
    assert g1_ent["alpha_two_sided"] == pytest.approx(0.05)


def test_holm_step_down_claims_second_metric_at_full_alpha():
    # S = 2: m1 has p = 0.000977 < 0.025 (11 wins/0 losses), m2 has p = 0.03857 < 0.05 (10 wins/2 losses)
    n = 20
    m1 = _make_pair([0.0] * 11 + [1.0] * 9, [1.0] * n)
    m2 = _make_pair([0.0] * 10 + [1.0] * 10, [1.0] * 10 + [0.0] * 2 + [1.0] * 8)
    assert m1.p < 0.025
    assert 0.025 < m2.p < 0.05

    d = evaluate_multi_metric(
        {"m1": m1, "m2": m2},
        ["m1:superiority", "m2:superiority"],
        metric_policy="holm",
        alpha=0.05,
        wealth=0.20,
        looks=4,
    )
    assert d.verdict == Verdict.COMMIT
    assert set(d.detail["winning_metrics"]) == {"m1", "m2"}


# ---------------------------------------------------------------------------
# 4. Harm reject multiplicity fix (Bonferroni alpha_t / (S + G))
# ---------------------------------------------------------------------------


def test_harm_reject_uses_bonferroni_across_all_k_metrics():
    # K = 4 metrics, look_alpha = 0.05 -> harm_alpha = 0.0125.
    # m_neg has 0 wins / 6 losses -> p = 2/64 = 0.03125 (< 0.05, but >= 0.0125):
    # should NOT false-REJECT (it abstains/blocks instead).
    n = 30
    flat = _make_pair([1.0] * n, [1.0] * n)
    mild_neg = _make_pair([1.0] * n, [0.0] * 6 + [1.0] * (n - 6))
    assert 0.0125 < mild_neg.p < 0.05

    d_mild = evaluate_multi_metric(
        {"a": flat, "b": flat, "c": flat, "d": mild_neg},
        ["a:superiority", "b:superiority", "c:superiority", "d:superiority"],
        metric_policy="holm",
        alpha=0.05,
        wealth=0.20,
        looks=4,
    )
    assert d_mild.detail["harm_alpha"] == pytest.approx(0.0125)
    assert d_mild.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d_mild.detail["rejected_metrics"] == []

    # Severe regression: 0 wins / 10 losses -> p = 2/1024 = 0.00195 < 0.0125 -> REJECT!
    severe_neg = _make_pair([1.0] * n, [0.0] * 10 + [1.0] * (n - 10))
    assert severe_neg.p < 0.0125
    d_sev = evaluate_multi_metric(
        {"a": flat, "b": flat, "c": flat, "d": severe_neg},
        ["a:superiority", "b:superiority", "c:superiority", "d:superiority"],
        metric_policy="holm",
        alpha=0.05,
        wealth=0.20,
        looks=4,
    )
    assert d_sev.verdict == Verdict.REJECT
    assert d_sev.detail["caught_by"] == "metric_harm"
    assert d_sev.detail["rejected_metrics"] == ["d"]


# ---------------------------------------------------------------------------
# 5. Correlated-metric Type-I / FWER calibration (Monte Carlo)
# ---------------------------------------------------------------------------


def test_correlated_metrics_type1_and_fwer_calibration():
    rng = random.Random(2026)
    n_trials = 250
    n_tasks = 20
    alpha = 0.05

    iut_fp = 0
    holm_fp = 0
    for _ in range(n_trials):
        # Generate 3 strongly correlated (positive & negative) null binary paired diffs
        b1, c1, b2, c2, b3, c3 = [], [], [], [], [], []
        for _ in range(n_tasks):
            u = rng.random()
            # Metric 1: pure null (0.5/0.5 symmetric flips)
            flip1 = 1 if u < 0.25 else (-1 if u < 0.50 else 0)
            # Metric 2: positively correlated with Metric 1
            flip2 = flip1 if rng.random() < 0.8 else (1 if rng.random() < 0.5 else -1)
            # Metric 3: negatively correlated with Metric 1 (violates PRDS!)
            flip3 = -flip1 if rng.random() < 0.8 else (1 if rng.random() < 0.5 else -1)
            for b, c, fl in ((b1, c1, flip1), (b2, c2, flip2), (b3, c3, flip3)):
                if fl == 1:
                    b.append(0.0)
                    c.append(1.0)
                elif fl == -1:
                    b.append(1.0)
                    c.append(0.0)
                else:
                    b.append(1.0)
                    c.append(1.0)
        res = {
            "m1": _make_pair(b1, c1),
            "m2": _make_pair(b2, c2),
            "m3": _make_pair(b3, c3),
        }
        d_iut = evaluate_multi_metric(
            res,
            ["m1:superiority", "m2:superiority", "m3:superiority"],
            metric_policy="iut",
            alpha=alpha,
            wealth=alpha * 4,
            looks=4,
        )
        d_holm = evaluate_multi_metric(
            res,
            ["m1:superiority", "m2:superiority", "m3:superiority"],
            metric_policy="holm",
            alpha=alpha,
            wealth=alpha * 4,
            looks=4,
        )
        if d_iut.verdict == Verdict.COMMIT:
            iut_fp += 1
        if d_holm.verdict == Verdict.COMMIT:
            holm_fp += 1

    # Both must stay strictly calibrated <= alpha (one-sided positive commit is <= alpha/2)
    assert iut_fp / n_trials <= 0.05
    assert holm_fp / n_trials <= 0.05


# ---------------------------------------------------------------------------
# 6. Input validation BEFORE any alpha is spent + binary-only pass@k
# ---------------------------------------------------------------------------


def test_validation_before_alpha_spend_and_binary_only_pass_at_k(tmp_path: Path):
    ledger = tmp_path / "ledger.jsonl"

    # Mismatched task IDs across metrics -> InputError naming missing IDs, zero ledger events
    base = {
        "accuracy": {"t0": 0.0, "t1": 1.0, "t2": 1.0},
        "faithfulness": {"t0": 1.0, "t1": 1.0},  # missing t2!
    }
    cand = {
        "accuracy": {"t0": 1.0, "t1": 1.0, "t2": 1.0},
        "faithfulness": {"t0": 1.0, "t1": 1.0},
    }
    with pytest.raises(InputError, match="t2"):
        compare_runs(
            base,
            cand,
            metrics=["accuracy:superiority", "faithfulness:non-inferior:0.05"],
            ledger_path=ledger,
        )
    assert not ledger.exists() or read_ledger(ledger) == []

    # Incomplete telemetry with active guardrail -> InputError, zero alpha spent
    with pytest.raises(InputError, match="incomplete guardrail telemetry"):
        evaluate_multi_metric(
            {"accuracy": _make_pair([0.0] * 10, [1.0] * 10)},
            ["accuracy:superiority"],
            guardrails=Guardrails(max_cost_usd=0.05),
            meta_pairs=[],
            ledger_path=ledger,
        )
    assert not ledger.exists() or read_ledger(ledger) == []

    # Binary vs continuous multi-trial pass@k check
    tasks = [Task(id=f"t{i}", tags={}) for i in range(12)]
    bin_trials = eval_pair_trials(tasks, lambda t: ([0.0, 1.0, 0.0], [1.0, 1.0, 1.0]))
    cont_trials = eval_pair_trials(tasks, lambda t: ([0.4, 0.5, 0.6], [0.7, 0.8, 0.9]))
    d = evaluate_multi_metric(
        {"bin_m": bin_trials, "cont_m": cont_trials},
        ["bin_m:superiority", "cont_m:superiority"],
        metric_policy="iut",
        alpha=0.05,
        wealth=0.20,
        looks=4,
    )
    bin_ent = next(m for m in d.detail["metrics"] if m["name"] == "bin_m")
    cont_ent = next(m for m in d.detail["metrics"] if m["name"] == "cont_m")
    assert "pass_at_k" in bin_ent["trials_info"]
    assert "pass_power_k" in bin_ent["trials_info"]
    assert "pass_at_k" not in cont_ent["trials_info"]
    assert "pass_power_k" not in cont_ent["trials_info"]


# ---------------------------------------------------------------------------
# 7. Ledger policy persistence, audit_multi_metric, SAFFRON & ledger merge
# ---------------------------------------------------------------------------


def test_ledger_policy_persistence_audit_and_saffron_merge(tmp_path: Path):
    ledger = tmp_path / "ledger.jsonl"
    n = 120
    acc_win = _make_pair([0.0] * 15 + [1.0] * (n - 15), [1.0] * n)
    faith_ok = _make_pair([1.0] * n, [1.0] * n)

    d = evaluate_multi_metric(
        {"accuracy": acc_win, "faithfulness": faith_ok},
        ["accuracy:superiority", "faithfulness:non-inferior:0.05"],
        artifact_id="pr-101",
        family="multi-fam",
        alpha=0.05,
        multiplicity="saffron",
        ledger_path=ledger,
    )
    assert d.verdict == Verdict.COMMIT

    # Committed set & stored policy round-trip cleanly from ledger
    committed = committed_from_ledger(ledger)
    assert [m.id for m in committed] == ["pr-101"]
    pols = policies_from_ledger(ledger)
    assert pols["pr-101"]["mode"] == "multi_metric"
    assert pols["pr-101"]["metric_policy"] == "iut"
    assert [m["name"] for m in pols["pr-101"]["metrics"]] == ["accuracy", "faithfulness"]

    # Single-metric Gate.audit() warns and marks unaudited instead of silently skipping or crashing
    tasks = [Task(id=f"t{i}", tags={}) for i in range(10)]
    gate = Gate(run=lambda t, cfg: 1.0, dev=tasks, ledger_path=str(ledger))
    mm_audit = gate.audit({})
    assert len(mm_audit) == 1
    assert mm_audit[0].detail["status"] == "unaudited_multi_metric"
    assert "warning" in mm_audit[0].detail

    # audit_multi_metric keeps healthy commit, revokes on confirmed metric harm
    d_keep = audit_multi_metric(ledger, "pr-101", {"accuracy": acc_win, "faithfulness": faith_ok})
    assert d_keep.detail["status"] == "kept"

    faith_bad = _make_pair([1.0] * n, [0.0] * 40 + [1.0] * (n - 40))
    d_rev = audit_multi_metric(ledger, "pr-101", {"accuracy": acc_win, "faithfulness": faith_bad})
    assert d_rev.detail["status"] == "revoked"
    assert d_rev.verdict == Verdict.REJECT
    assert committed_from_ledger(ledger) == []

    # Cross-PR read-only fragment + merge_fragments replay under SAFFRON
    ledger2 = tmp_path / "ledger2.jsonl"
    frag1: dict = {}
    d_p1 = evaluate_multi_metric(
        {"accuracy": acc_win, "faithfulness": faith_ok},
        ["accuracy:superiority", "faithfulness:non-inferior:0.05"],
        artifact_id="pr-201",
        family="fam-s",
        alpha=0.05,
        multiplicity="saffron",
        ledger_path=ledger2,
        ledger_read_only=True,
        fragment_out=frag1,
    )
    assert d_p1.verdict == Verdict.COMMIT
    assert d_p1.detail["provisional"] is True
    frag1["pr_number"] = 201
    p1_path = write_fragment(tmp_path / "frag201.json", frag1)
    res = merge_fragments(ledger2, [p1_path])
    assert len(res["merged"]) == 1
    assert policies_from_ledger(ledger2)["pr-201"]["mode"] == "multi_metric"


# ---------------------------------------------------------------------------
# 8. CLI `gateadapt compare --metric` + Markdown/JSON/JUnit end-to-end
# ---------------------------------------------------------------------------


def test_cli_compare_multi_metric_end_to_end(tmp_path: Path):
    base_f = tmp_path / "base.jsonl"
    cand_f = tmp_path / "cand.jsonl"
    n = 120
    b_rows = []
    c_rows = []
    for i in range(n):
        b_rows.append(
            {
                "id": f"t{i}",
                "scores": {"accuracy": 0.0 if i < 15 else 1.0, "faithfulness": 1.0},
                "cost_usd": 0.02,
            }
        )
        c_rows.append(
            {
                "id": f"t{i}",
                "scores": {"accuracy": 1.0, "faithfulness": 1.0},
                "cost_usd": 0.025,
            }
        )
    base_f.write_text("\n".join(json.dumps(r) for r in b_rows) + "\n", encoding="utf-8")
    cand_f.write_text("\n".join(json.dumps(r) for r in c_rows) + "\n", encoding="utf-8")

    md_out = tmp_path / "summary.md"
    junit_out = tmp_path / "junit.xml"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gateadapt",
            "compare",
            str(base_f),
            str(cand_f),
            "--metric",
            "accuracy:superiority",
            "--metric",
            "faithfulness:non-inferior:0.05",
            "--max-cost",
            "0.05",
            "--json",
            "--summary-file",
            str(md_out),
            "--junit",
            str(junit_out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    blob = json.loads(proc.stdout)
    assert blob["verdict"] == "commit"
    assert blob["detail"]["mode"] == "multi_metric"
    assert blob["detail"]["metric_policy"] == "iut"
    assert len(blob["detail"]["metrics"]) == 2

    md = md_out.read_text(encoding="utf-8")
    assert "#### Metrics for" in md
    assert "`accuracy`" in md
    assert "`faithfulness`" in md

    root = ET.fromstring(junit_out.read_text(encoding="utf-8"))
    assert root.tag == "testsuites"

    # Format helpers direct smoke check
    d = compare_runs(
        base_f,
        cand_f,
        metrics=["accuracy:superiority", "faithfulness:non-inferior:0.05"],
    )
    assert "multi-metric" in format_markdown(d).lower() or "`iut`" in format_markdown(d)
    assert json.loads(format_json(d))["verdict"] == "commit"
    assert "<testsuite" in format_junit(d)


# ---------------------------------------------------------------------------
# 9. Large-n sign_flip performance + exactness & EROFS read-only mount cache
# ---------------------------------------------------------------------------


def test_sign_flip_large_n_speed_and_exactness():
    rng = random.Random(123)
    diffs_null = [rng.uniform(-0.5, 0.5) for _ in range(2000)]
    diffs_sig = [rng.uniform(0.05, 0.55) for _ in range(2000)]

    t0 = time.perf_counter()
    p_null = sign_flip_p(diffs_null)
    ci_null = sign_flip_ci(diffs_null, 0.95)
    p_sig = sign_flip_p(diffs_sig)
    ci_sig = sign_flip_ci(diffs_sig, 0.95)
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0, f"sign_flip n=2000 took {elapsed:.2f}s (expected < 3.0s)"
    assert p_null > 0.05
    assert ci_null[0] <= 0.0 <= ci_null[1]
    assert p_sig < 0.001
    assert ci_sig[0] > 0.25

    # Exact decimal ties & distinguishable near-ties
    assert sign_flip_p([0.7] * 167 + [-0.7] * 133) > 0.05
    assert sign_flip_p([-0.5] * 7 + [0.5] * 15 + [0.500000000003] * 2) < 0.05

    # Exact arm-swap mirroring
    ci_neg = sign_flip_ci([-d for d in diffs_null], 0.95)
    assert abs(ci_null[0] + ci_neg[1]) < 1e-12
    assert abs(ci_null[1] + ci_neg[0]) < 1e-12

    # Strict SAFFRON alpha retains informative bounds
    lo_strict, hi_strict = sign_flip_ci([0.5] * 30, level=1.0 - 0.000311)
    assert lo_strict == pytest.approx(0.5)
    assert hi_strict == pytest.approx(0.5)


def test_episode_cache_erofs_read_only_mount(tmp_path: Path):
    cache_path = tmp_path / "episodes.json"
    c1 = EpisodeCache(str(cache_path))
    c1.append("k1", 0.75, meta={"cost_usd": 0.01})
    c1.save()

    # Simulate a Docker :ro mount where opening the lock file raises EROFS
    with mock.patch(
        "gateadapt.cache.ledger_lock",
        side_effect=OSError(errno.EROFS, "Read-only file system"),
    ):
        c2 = EpisodeCache(str(cache_path))
    assert c2._data["k1"] == [0.75]
    assert c2.get_meta("k1", 0) == {"cost_usd": 0.01}


# ---------------------------------------------------------------------------
# 10. PR #8 Devin Review regressions (all 7 findings)
# ---------------------------------------------------------------------------


def test_pr8_review_disjoint_probe_and_g0_scope_validation(tmp_path: Path):
    n = 12
    base = {"accuracy": {f"t{i}": 0.0 for i in range(n)}, "faith": {f"t{i}": 1.0 for i in range(n)}}
    cand = {"accuracy": {f"t{i}": 1.0 for i in range(n)}, "faith": {f"t{i}": 1.0 for i in range(n)}}

    # 1. Probe reusing dev task IDs must fail with InputError before spending alpha
    ledger = tmp_path / "ledger.jsonl"
    with pytest.raises(InputError, match="dev and probe decks share"):
        compare_runs(
            base,
            cand,
            probe_base=base,
            probe_cand=cand,
            metrics=["accuracy:superiority", "faith:non-inferior:0.05"],
            ledger_path=ledger,
        )
    assert not ledger.exists() or read_ledger(ledger) == []

    # 2a. Unknown negated tag in scope must G0-REJECT without spending alpha
    tasks = [Task(id=f"t{i}", tags={"domain": "math"}) for i in range(n)]
    d_typo = compare_runs(
        base,
        cand,
        tasks=tasks,
        scope="not(tags.typo == true)",
        metrics=["accuracy:superiority"],
        ledger_path=ledger,
    )
    assert d_typo.verdict == Verdict.REJECT
    assert d_typo.detail.get("g0_violations")

    # 2b. Stateful kind on partial scope must G0-REJECT
    d_stateful = compare_runs(
        base,
        cand,
        tasks=tasks,
        kind="memory_rule",
        scope="tags.domain == 'math'",
        metrics=["accuracy:superiority"],
    )
    assert d_stateful.verdict == Verdict.REJECT
    assert d_stateful.detail.get("g0_violations")


def test_pr8_review_default_family_alpha_and_exhausted_reports(tmp_path: Path):
    from gateadapt.cli import _print_verdict

    ledger = tmp_path / "ledger.jsonl"
    n = 20
    # 10 wins / 2 losses -> p = 0.038574... (< 0.05, > 0.025)
    base_win = {"acc": {f"t{i}": (0.0 if i < 10 else 1.0) for i in range(n)}}
    cand_win = {"acc": {f"t{i}": (0.0 if 10 <= i < 12 else 1.0) for i in range(n)}}
    flat = {"acc": {f"t{i}": 1.0 for i in range(n)}}

    # 5. Default compare_runs with --metric must use nominal alpha = 0.05 (looks=2), matching --scorer
    d_single = compare_runs(base_win["acc"], cand_win["acc"])
    d_multi = compare_runs(base_win, cand_win, metrics=["acc:superiority"])
    assert d_single.verdict == Verdict.COMMIT
    assert d_multi.verdict == Verdict.COMMIT
    assert d_multi.detail["alpha"] == pytest.approx(0.05)

    # 3. Without --family, unrelated artifact IDs do not share an alpha pool
    for _ in range(3):
        compare_runs(
            flat,
            flat,
            artifact_id="pr-alpha",
            metrics=["acc:superiority"],
            ledger_path=ledger,
        )
    d_other = compare_runs(
        base_win,
        cand_win,
        artifact_id="pr-beta",
        metrics=["acc:superiority"],
        ledger_path=ledger,
    )
    assert d_other.verdict == Verdict.COMMIT

    # 6. Exhausted family budget renders cleanly in text, Markdown, JUnit, and JSON
    d_ex = compare_runs(
        base_win,
        cand_win,
        artifact_id="pr-alpha",
        metrics=["acc:superiority"],
        ledger_path=ledger,
    )
    assert d_ex.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d_ex.detail["reason"] == "family_budget_exhausted"
    assert "region_n" not in d_ex.detail
    _print_verdict(d_ex)
    assert "alpha budget" in format_markdown(d_ex).lower()
    assert "exhausted" in format_junit(d_ex).lower()
    assert json.loads(format_json(d_ex))["detail"]["reason"] == "family_budget_exhausted"


def test_pr8_review_audit_telemetry_and_empty_first_metric(tmp_path: Path):
    ledger = tmp_path / "ledger.jsonl"
    n = 12
    acc_win = _make_pair([0.0] * n, [1.0] * n)
    meta_ok = [(f"t{i}", {"cost_usd": 0.01}, {"cost_usd": 0.02}) for i in range(n)]

    d = evaluate_multi_metric(
        {"accuracy": acc_win},
        ["accuracy:superiority"],
        artifact_id="pr-cost",
        guardrails=Guardrails(max_cost_usd=0.05),
        meta_pairs=meta_ok,
        alpha=0.05,
        wealth=0.20,
        looks=4,
        ledger_path=ledger,
    )
    assert d.verdict == Verdict.COMMIT

    # 4. Re-audit without telemetry (or partial telemetry) must fail closed with InputError
    with pytest.raises(InputError, match="incomplete guardrail telemetry"):
        audit_multi_metric(ledger, "pr-cost", {"accuracy": acc_win})
    with pytest.raises(InputError, match="incomplete guardrail telemetry"):
        audit_multi_metric(ledger, "pr-cost", {"accuracy": acc_win}, meta_pairs=meta_ok[:-1])
    d_ok = audit_multi_metric(ledger, "pr-cost", {"accuracy": acc_win}, meta_pairs=meta_ok)
    assert d_ok.detail["status"] == "kept"

    # 7. Empty first metric + populated second metric must raise InputError in BOTH orders
    empty_res = eval_pair([], lambda t: (0.0, 0.0))
    ledger2 = tmp_path / "ledger2.jsonl"
    with pytest.raises(InputError, match="expected n=0"):
        evaluate_multi_metric(
            {"empty": empty_res, "full": acc_win},
            ["empty:superiority", "full:superiority"],
            metric_policy="iut",
            ledger_path=ledger2,
        )
    with pytest.raises(InputError, match="expected n=12"):
        evaluate_multi_metric(
            {"full": acc_win, "empty": empty_res},
            ["full:superiority", "empty:superiority"],
            metric_policy="iut",
            ledger_path=ledger2,
        )
    assert not ledger2.exists() or read_ledger(ledger2) == []


def test_ctrf_rejects_metric_flag(tmp_path: Path):
    """CTRF reports carry one pass/fail status per test and reject --metric with exit 2."""
    ctrf_payload = {
        "results": {
            "tests": [{"name": f"t{i}", "status": "passed"} for i in range(12)]
        }
    }
    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    base_p.write_text(json.dumps(ctrf_payload), encoding="utf-8")
    cand_p.write_text(json.dumps(ctrf_payload), encoding="utf-8")

    with pytest.raises(InputError, match="CTRF format does not support --scorer or --metric"):
        compare_runs(base_p, cand_p, fmt="ctrf", metrics=["accuracy:superiority"])

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gateadapt",
            "compare",
            str(base_p),
            str(cand_p),
            "--format",
            "ctrf",
            "--metric",
            "accuracy:superiority",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 2
    assert "CTRF format does not support --scorer or --metric" in proc.stderr


def test_mode_non_inferior_and_margin_rejected_with_metric(tmp_path: Path):
    """Passing --mode non-inferior or --margin alongside --metric exits 2 instead of ignoring them."""
    base_rows = [{"id": f"t{i}", "scores": {"accuracy": 0.0}} for i in range(12)]
    cand_rows = [{"id": f"t{i}", "scores": {"accuracy": 1.0}} for i in range(12)]
    base_p = tmp_path / "base.jsonl"
    cand_p = tmp_path / "cand.jsonl"
    base_p.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    cand_p.write_text("\n".join(json.dumps(r) for r in cand_rows) + "\n", encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"

    with pytest.raises(InputError, match="cannot combine --mode"):
        compare_runs(
            base_p,
            cand_p,
            metrics=["accuracy:superiority"],
            mode="non-inferior",
            ledger_path=ledger,
        )
    with pytest.raises(InputError, match="cannot combine --margin"):
        compare_runs(
            base_p,
            cand_p,
            metrics=["accuracy:superiority"],
            margin=0.02,
            ledger_path=ledger,
        )
    assert not ledger.exists()

    for extra_flags in (
        ["--mode", "non-inferior"],
        ["--mode", "non_inferior"],
        ["--margin", "0.03"],
        ["--margin", "0.02"],
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "gateadapt",
                "compare",
                str(base_p),
                str(cand_p),
                "--metric",
                "accuracy:superiority",
                "--ledger",
                str(ledger),
                *extra_flags,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert proc.returncode == 2, (
            f"expected exit 2 for {extra_flags}, got {proc.returncode}: {proc.stderr}"
        )
    assert not ledger.exists()


def test_audit_multi_metric_validates_alpha_and_min_n(tmp_path: Path):
    """audit_multi_metric rejects invalid alpha (not in (0, 1)) and min_n (< 1 or non-int)."""
    ledger = tmp_path / "ledger.jsonl"
    specs = [MetricSpec("accuracy", "superiority")]
    acc = _make_pair([0.0] * 14, [1.0] * 14)
    dec = evaluate_multi_metric(
        {"accuracy": acc},
        specs,
        artifact_id="m_audit_val",
        ledger_path=ledger,
    )
    assert dec.verdict == Verdict.COMMIT
    before = ledger.read_text(encoding="utf-8")

    for bad_alpha in (0.0, 1.0, -0.05, 1.5, float("nan"), float("inf"), True, False):
        with pytest.raises(InputError, match=r"alpha must be finite in \(0, 1\)"):
            audit_multi_metric(ledger, "m_audit_val", {"accuracy": acc}, alpha=bad_alpha)

    for bad_min_n in (0, -1, -10, False, True, 1.5):
        with pytest.raises(InputError, match="min_n must be an integer >= 1"):
            audit_multi_metric(
                ledger,
                "m_audit_val",
                {"accuracy": acc},
                min_n=bad_min_n,  # type: ignore[arg-type]
            )

    assert ledger.read_text(encoding="utf-8") == before
