"""Tests for v0.8 cross-PR ledger workflow: read-only provisional PR mode,
PR-number + mutation-ID fragments, and merge-order alpha budget replay."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gateadapt import (
    Gate,
    Mutation,
    Task,
    Verdict,
    compare_runs,
    format_markdown,
    fragment_filename,
    fragment_key,
    merge_fragments,
    read_ledger,
    write_fragment,
)
from gateadapt.cli import main as cli_main
from gateadapt.errors import InputError
from gateadapt.ledger import pools_from_ledger


def _tasks(n: int) -> list[Task]:
    return [Task(id=f"t{i}", tags={"kind": "qa"}) for i in range(n)]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. PR-number + mutation-ID fragment naming (stable across rebases)
# ---------------------------------------------------------------------------


def test_fragment_filename_keyed_by_pr_and_mutation_id():
    fn1 = fragment_filename(42, "concise_style")
    fn2 = fragment_filename("42", "concise_style")
    assert fn1 == fn2
    assert fn1.startswith("pr-42-concise_style-") and fn1.endswith(".json")
    assert fragment_key(42, "concise_style") == "pr-42:concise_style"

    # Distinct mutation IDs with similar slugs never collide
    assert fragment_filename(42, "a/b") != fragment_filename(42, "a_b")

    # Invalid PR numbers rejected cleanly
    for bad in (0, -3, "abc", True, ""):
        with pytest.raises(InputError):
            fragment_filename(bad, "m1")


def test_fragment_bytes_are_deterministic_without_wall_clock_churn(tmp_path: Path):
    from gateadapt.ledger import build_fragment

    f1 = build_fragment(
        mutation_id="prompt_v2",
        family="prompt",
        wealth=0.1,
        events=[{"event": "verdict", "verdict": "commit"}],
        pr_number=42,
    )
    f2 = build_fragment(
        mutation_id="prompt_v2",
        family="prompt",
        wealth=0.1,
        events=[{"event": "verdict", "verdict": "commit"}],
        pr_number=42,
    )
    b1 = write_fragment(tmp_path / "a", f1, is_dir=True).read_bytes()
    b2 = write_fragment(tmp_path / "b", f2, is_dir=True).read_bytes()
    assert b1 == b2
    assert b"created_at" not in b1


# ---------------------------------------------------------------------------
# 2. Read-only PR mode: never mutates ledger.jsonl, marks verdicts PROVISIONAL
# ---------------------------------------------------------------------------


def test_read_only_mode_does_not_write_ledger_and_marks_provisional(tmp_path: Path):
    ledger_p = tmp_path / "ledger.jsonl"
    tasks = _tasks(10)

    # Seed main ledger with one prior committed mutation
    g_main = Gate(
        run=lambda _t, cfg: 1.0 if cfg.get("m0") else 0.0,
        dev=tasks,
        draws=1,
        ledger_path=str(ledger_p),
    )
    m0 = Mutation(id="m0", kind="prompt", patch={"m0": True}, scope="all", family="prompts")
    d0 = g_main.admit({}, m0)
    assert d0.verdict == Verdict.COMMIT
    before_bytes = ledger_p.read_bytes()

    # PR job runs read-only against main's ledger
    g_pr = Gate(
        run=lambda _t, cfg: 1.0 if cfg.get("m1") else 0.0,
        dev=tasks,
        draws=1,
        ledger_path=str(ledger_p),
        ledger_read_only=True,
    )
    assert [m.id for m in g_pr.committed] == ["m0"]
    m1 = Mutation(id="m1", kind="prompt", patch={"m1": True}, scope="all", family="prompts")
    d1 = g_pr.admit({}, m1)

    assert d1.verdict == Verdict.COMMIT
    assert d1.detail.get("provisional") is True
    # Main ledger is byte-for-byte untouched
    assert ledger_p.read_bytes() == before_bytes
    assert g_pr.last_fragment is not None
    assert g_pr.last_fragment["mutation_id"] == "m1"
    assert g_pr.last_fragment["family"] == "prompts"

    # Markdown PR comment clearly labels verdict PROVISIONAL
    md = format_markdown([d1])
    assert "COMMIT (PROVISIONAL)" in md
    assert "Provisional PR verdict" in md


# ---------------------------------------------------------------------------
# 3. Concurrent PR alpha overspend refused in merge order on main
# ---------------------------------------------------------------------------


def test_concurrent_read_only_prs_refused_in_merge_order(tmp_path: Path):
    """Two PRs both see the exact same remaining alpha on main.
    Replaying fragments in merge order merges the first and refuses the second."""
    ledger_p = tmp_path / "ledger.jsonl"
    frag_dir = tmp_path / "ledger.d"

    # Family "prompts" has wealth=0.05 (2 looks of 0.025 without reserve).
    # Seed main with 1 prior abstain (spends 0.025, leaving 0.025 = 1 look).
    # Then PR #101 and PR #102 BOTH run read-only against main: both see 0.025
    # remaining and both spend 0.025!
    base_scores = {f"t{i}": 0.0 for i in range(10)}
    # 5 wins, 5 ties -> p=0.0625 -> ABSTAIN_WITH_RECORD (keeps its 0.025 look spend)
    cand_scores = {f"t{i}": (1.0 if i < 5 else 0.0) for i in range(10)}

    d_seed = compare_runs(
        base_scores,
        cand_scores,
        artifact_id="m_seed",
        family="prompts",
        alpha=0.05,
        wealth=0.05,
        ledger_path=ledger_p,
    )
    assert d_seed.verdict == Verdict.ABSTAIN_WITH_RECORD
    before_bytes = ledger_p.read_bytes()

    frag_101: dict = {}
    d101 = compare_runs(
        base_scores,
        cand_scores,
        artifact_id="m_pr101",
        family="prompts",
        alpha=0.05,
        wealth=0.05,
        ledger_path=ledger_p,
        ledger_read_only=True,
        fragment_out=frag_101,
    )
    assert d101.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d101.detail["provisional"] is True
    frag_101["pr_number"] = 101
    frag_101["fragment_key"] = fragment_key(101, "m_pr101")
    p101 = write_fragment(frag_dir, frag_101, is_dir=True)

    frag_102: dict = {}
    d102 = compare_runs(
        base_scores,
        cand_scores,
        artifact_id="m_pr102",
        family="prompts",
        alpha=0.05,
        wealth=0.05,
        ledger_path=ledger_p,
        ledger_read_only=True,
        fragment_out=frag_102,
    )
    assert d102.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d102.detail["provisional"] is True
    frag_102["pr_number"] = 102
    frag_102["fragment_key"] = fragment_key(102, "m_pr102")
    p102 = write_fragment(frag_dir, frag_102, is_dir=True)

    # Main ledger still untouched before merge
    assert ledger_p.read_bytes() == before_bytes

    # Merge in order [PR #101, PR #102]: #101 merges, #102 is REFUSED!
    res = merge_fragments(ledger_p, [p101, p102])
    assert [m["pr_number"] for m in res["merged"]] == [101]
    assert [r["pr_number"] for r in res["refused"]] == [102]
    assert res["refused"][0]["reason"] == "family_budget_exhausted"

    # Family spend never exceeded wealth=0.05
    pools = pools_from_ledger(ledger_p)
    assert pools["prompts"]["spent"] <= 0.05 + 1e-12

    # Merged verdict event has provisional stripped and pr_number attached
    verdicts = [ev for ev in read_ledger(ledger_p) if ev.get("event") == "verdict"]
    assert len(verdicts) == 2
    assert verdicts[1]["pr_number"] == 101
    assert "provisional" not in verdicts[1]["detail"]

    # Re-merging PR #101 is idempotent (skipped, not double-spent)
    res_again = merge_fragments(ledger_p, [p101])
    assert res_again["merged"] == []
    assert res_again["refused"] == []
    assert len(res_again["skipped"]) == 1
    assert pools_from_ledger(ledger_p)["prompts"]["spent"] <= 0.05 + 1e-12

    # Reverse merge order on a copy of the seeded ledger merges #102 and refuses #101
    ledger_rev = tmp_path / "ledger_rev.jsonl"
    ledger_rev.write_bytes(before_bytes)
    res_rev = merge_fragments(ledger_rev, [p102, p101])
    assert [m["pr_number"] for m in res_rev["merged"]] == [102]
    assert [r["pr_number"] for r in res_rev["refused"]] == [101]


# ---------------------------------------------------------------------------
# 4. End-to-end CLI workflow: compare --fragment-dir + ledger merge
# ---------------------------------------------------------------------------


def test_cli_cross_pr_compare_and_ledger_merge(tmp_path: Path, capsys):
    base_p = _write_jsonl(tmp_path / "base.jsonl", [{"id": f"t{i}", "score": 0.0} for i in range(10)])
    # 5 wins -> ABSTAIN (keeps its 0.05 look spend)
    cand_p = _write_jsonl(
        tmp_path / "cand.jsonl",
        [{"id": f"t{i}", "score": 1.0 if i < 5 else 0.0} for i in range(10)],
    )
    ledger_p = tmp_path / "ledger.jsonl"
    frag_dir = tmp_path / "ledger.d"

    # Seed main with 1 prior abstain (uses 1 of 2 looks of 0.025 in wealth=0.05)
    rc_seed = cli_main([
        "compare", str(base_p), str(cand_p),
        "--id", "mut_seed",
        "--family", "fam1",
        "--alpha", "0.05",
        "--wealth", "0.05",
        "--ledger", str(ledger_p),
    ])
    assert rc_seed == 3
    capsys.readouterr()
    before_bytes = ledger_p.read_bytes()

    # PR #10 and PR #11 both run compare with --fragment-dir + --pr-number
    rc1 = cli_main([
        "compare", str(base_p), str(cand_p),
        "--id", "mut_a",
        "--family", "fam1",
        "--alpha", "0.05",
        "--wealth", "0.05",
        "--ledger", str(ledger_p),
        "--fragment-dir", str(frag_dir),
        "--pr-number", "10",
        "--markdown",
    ])
    assert rc1 == 3  # ABSTAIN
    out1 = capsys.readouterr().out
    assert "ABSTAIN (PROVISIONAL)" in out1
    assert ledger_p.read_bytes() == before_bytes

    # Rebase/re-run PR #10 -> overwrites the EXACT same fragment file (no duplicate!)
    rc1_rebase = cli_main([
        "compare", str(base_p), str(cand_p),
        "--id", "mut_a",
        "--family", "fam1",
        "--alpha", "0.05",
        "--wealth", "0.05",
        "--ledger", str(ledger_p),
        "--fragment-dir", str(frag_dir),
        "--pr-number", "10",
    ])
    assert rc1_rebase == 3
    capsys.readouterr()
    assert len(list(frag_dir.glob("*.json"))) == 1

    # PR #11 runs against the same untouched main ledger
    rc2 = cli_main([
        "compare", str(base_p), str(cand_p),
        "--id", "mut_b",
        "--family", "fam1",
        "--alpha", "0.05",
        "--wealth", "0.05",
        "--ledger", str(ledger_p),
        "--fragment-dir", str(frag_dir),
        "--pr-number", "11",
    ])
    assert rc2 == 3
    capsys.readouterr()
    assert len(list(frag_dir.glob("*.json"))) == 2

    # Ambiguous unordered multi-file directory is refused (exit 2)
    rc_ambig = cli_main([
        "ledger", "merge",
        "--ledger", str(ledger_p),
        str(frag_dir),
    ])
    assert rc_ambig == 2
    capsys.readouterr()

    # Pass explicit fragment paths in authoritative merge order: PR #10 then PR #11
    f10 = next(frag_dir.glob("pr-10-*.json"))
    f11 = next(frag_dir.glob("pr-11-*.json"))
    rc_merge = cli_main([
        "ledger", "merge",
        "--ledger", str(ledger_p),
        "--delete-merged",
        "--json",
        str(f10),
        str(f11),
    ])
    assert rc_merge == 1
    report = json.loads(capsys.readouterr().out)
    assert [m["pr_number"] for m in report["merged"]] == [10]
    assert [r["pr_number"] for r in report["refused"]] == [11]
    # Merged fragment was deleted; refused fragment remains on disk
    remaining_files = list(frag_dir.glob("*.json"))
    assert len(remaining_files) == 1
    assert remaining_files[0].name.startswith("pr-11-")
