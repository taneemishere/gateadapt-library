"""Tests for offline eval adapters (`gateadapt compare`) and external command runner (`--cmd`)."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

from gateadapt import (
    EvalScore,
    Task,
    Verdict,
    command_run,
    compare_runs,
    detect_format,
    load_eval_run,
)
from gateadapt.cli import main
from gateadapt.errors import AgentError, InputError

EX = Path(__file__).resolve().parent.parent / "examples"


# ------------------------------------------------------- fixture builders


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _write_inspect_zip(
    path: Path,
    samples: list[dict],
    *,
    status: str = "success",
    extra_entries: list[tuple[str, dict]] | None = None,
) -> Path:
    import warnings

    with warnings.catch_warnings():
        # Writing a duplicate zip entry on purpose to test Inspect's re-log semantics
        warnings.filterwarnings("ignore", message="Duplicate name:", category=UserWarning)
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("header.json", json.dumps({"version": 2, "status": status}))
            for s in samples:
                ep = s.get("epoch", 1)
                zf.writestr(f"samples/{s['id']}_epoch_{ep}.json", json.dumps(s))
            for fname, obj in extra_entries or []:
                zf.writestr(fname, json.dumps(obj))
    return path


def _write_promptfoo_json(path: Path, rows: list[dict]) -> Path:
    blob = {
        "evalId": "eval-test",
        "results": {"version": 3, "timestamp": "2026-12-13T00:00:00Z", "results": rows},
    }
    path.write_text(json.dumps(blob), encoding="utf-8")
    return path


def _write_harbor_job(job_dir: Path, trials: list[tuple[str, dict | float, str]]) -> Path:
    """Create a Harbor job directory. Each item is (trial_dir_name, reward, mode)
    where mode is 'result', 'reward_json', 'reward_txt', or 'ctrf'."""
    job_dir.mkdir(parents=True, exist_ok=True)
    for dirname, payload, mode in trials:
        tdir = job_dir / dirname
        vdir = tdir / "verifier"
        vdir.mkdir(parents=True, exist_ok=True)
        if mode == "result":
            (tdir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        elif mode == "reward_json":
            (vdir / "reward.json").write_text(json.dumps(payload), encoding="utf-8")
        elif mode == "reward_txt":
            (vdir / "reward.txt").write_text(str(payload) + "\n", encoding="utf-8")
        elif mode == "ctrf":
            (vdir / "ctrf.json").write_text(json.dumps(payload), encoding="utf-8")
    return job_dir


# ----------------------------------------------------------- format loaders


def test_jsonl_and_json_array_loader(tmp_path):
    p = _write_jsonl(
        tmp_path / "run.jsonl",
        [
            {"id": "t1", "score": 1.0, "tags": {"domain": "acme"}},
            {"task_id": "t2", "passed": False, "metadata": {"domain": "nimbus", "nested": [1, 2]}},
            {"case_id": "t3", "scores": {"acc": 0.75}, "tags": {"domain": "acme"}},
        ],
    )
    assert detect_format(p) == "jsonl"
    got = load_eval_run(p)
    assert got["t1"] == EvalScore("t1", 1.0, {"domain": "acme"})
    assert got["t2"] == EvalScore("t2", 0.0, {"domain": "nimbus"})
    assert got["t3"].score == 0.75

    arr = tmp_path / "run.json"
    arr.write_text(json.dumps([{"id": "a", "scores": {"f1": 0.5, "em": 1.0}}]), encoding="utf-8")
    assert detect_format(arr) == "jsonl"
    with pytest.raises(InputError, match="multiple scorers"):
        load_eval_run(arr)
    assert load_eval_run(arr, scorer="em")["a"].score == 1.0


def test_jsonl_validation_errors(tmp_path):
    dup = _write_jsonl(tmp_path / "dup.jsonl", [{"id": "x", "score": 1}, {"id": "x", "score": 0}])
    with pytest.raises(InputError, match="duplicate task id"):
        load_eval_run(dup)

    oob = _write_jsonl(tmp_path / "oob.jsonl", [{"id": "x", "score": 1.5}])
    with pytest.raises(InputError, match="outside \\[0, 1\\]"):
        load_eval_run(oob)

    bad_tags = _write_jsonl(tmp_path / "bt.jsonl", [{"id": "x", "score": 1, "tags": "nope"}])
    with pytest.raises(InputError, match="must be a JSON object"):
        load_eval_run(bad_tags)


def test_csv_loader_and_tags(tmp_path):
    p = tmp_path / "scores.csv"
    # UTF-8 with BOM to verify utf-8-sig handling
    p.write_text(
        "\ufeffid,score,tag.domain,tags.hard,retries\n"
        "t1,true,acme,true,2\n"
        "t2,0.25,nimbus,false,0\n",
        encoding="utf-8",
    )
    assert detect_format(p) == "csv"
    got = load_eval_run(p)
    assert got["t1"] == EvalScore("t1", 1.0, {"domain": "acme", "hard": True, "retries": 2})
    assert got["t2"] == EvalScore("t2", 0.25, {"domain": "nimbus", "hard": False, "retries": 0})

    dup = tmp_path / "dup.csv"
    dup.write_text("id,score\nt1,1\nt1,0\n", encoding="utf-8")
    with pytest.raises(InputError, match="duplicate task id"):
        load_eval_run(dup)


def test_inspect_eval_zip_and_json_loader(tmp_path):
    samples = [
        {"id": "s1", "epoch": 1, "scores": {"match": {"value": "C"}}, "metadata": {"cat": "math"}},
        {"id": "s2", "epoch": 1, "scores": {"match": {"value": "I"}}, "metadata": {"cat": "code"}},
        {"id": "s3", "epoch": 1, "scores": {"match": {"value": "P"}}, "metadata": {"cat": "math"}},
    ]
    # Include a superseded zip entry for s2 to verify last-entry-wins like Inspect itself
    z = _write_inspect_zip(
        tmp_path / "run.eval",
        samples,
        extra_entries=[
            ("samples/s2_epoch_1.json", {"id": "s2", "epoch": 1, "scores": {"match": {"value": "C"}}}),
        ],
    )
    assert detect_format(z) == "inspect"
    got = load_eval_run(z)
    assert got["s1"].score == 1.0 and got["s1"].tags == {"cat": "math"}
    assert got["s2"].score == 1.0  # updated by last entry
    assert got["s3"].score == 0.5

    # Multi-epoch averages per case ID (cases remain the sampling unit)
    multi = _write_inspect_zip(
        tmp_path / "multi.eval",
        [
            {"id": "s1", "epoch": 1, "scores": {"m": {"value": "C"}}},
            {"id": "s1", "epoch": 2, "scores": {"m": {"value": "I"}}},
        ],
    )
    assert load_eval_run(multi)["s1"].score == 0.5

    # JSON Inspect log + composite scorer selection
    j = tmp_path / "log.json"
    j.write_text(
        json.dumps(
            {
                "version": 2,
                "status": "success",
                "eval": {"task": "demo"},
                "samples": [
                    {
                        "id": "s1",
                        "scores": {"rubric": {"value": {"acc": 1.0, "fmt": 0.5}}, "em": {"value": 0}},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert detect_format(j) == "inspect"
    with pytest.raises(InputError, match="multiple scorers"):
        load_eval_run(j)
    assert load_eval_run(j, scorer="rubric.fmt")["s1"].score == 0.5
    assert load_eval_run(j, scorer="em")["s1"].score == 0.0

    # Incomplete Inspect run is refused
    err_log = _write_inspect_zip(tmp_path / "err.eval", samples, status="error")
    with pytest.raises(InputError, match="incomplete run"):
        load_eval_run(err_log)


def test_promptfoo_json_and_jsonl_loader(tmp_path):
    # Different per-cell UUIDs in row.id across runs must still pair via testIdx / testCase.metadata.id
    p = _write_promptfoo_json(
        tmp_path / "pf.json",
        [
            {
                "id": "uuid-run1-a",
                "testIdx": 0,
                "promptIdx": 0,
                "success": True,
                "score": 1.0,
                "namedScores": {"safety": 1.0, "accuracy": 0.8},
                "vars": {"lang": "en"},
                "testCase": {"metadata": {"id": "case-a", "domain": "acme"}},
            },
            {
                "id": "uuid-run1-b",
                "testIdx": 1,
                "promptIdx": 0,
                "success": False,
                "score": 0.0,
                "namedScores": {"safety": 1.0, "accuracy": 0.2},
                "testCase": {},
            },
        ],
    )
    assert detect_format(p) == "promptfoo"
    got = load_eval_run(p)
    assert got["case-a"] == EvalScore("case-a", 1.0, {"lang": "en", "domain": "acme"})
    assert got["test-1"].score == 0.0
    assert load_eval_run(p, scorer="accuracy")["case-a"].score == 0.8

    # JSONL promptfoo export auto-detected
    jl = _write_jsonl(
        tmp_path / "pf.jsonl",
        [{"testIdx": 0, "promptIdx": 0, "success": True, "score": 1.0, "gradingResult": {"pass": True}}],
    )
    assert detect_format(jl) == "promptfoo"
    assert load_eval_run(jl)["test-0"].score == 1.0

    # Grader / transport error refused
    bad = _write_promptfoo_json(
        tmp_path / "pf_err.json",
        [{"testIdx": 0, "failureReason": 2, "score": 0.0, "success": False}],
    )
    with pytest.raises(InputError, match="error"):
        load_eval_run(bad)


def test_harbor_job_dir_and_summary_and_ctrf(tmp_path):
    job = _write_harbor_job(
        tmp_path / "job_base",
        [
            (
                "task-alpha__AbC123",
                {"task_name": "task-alpha", "verifier_result": {"rewards": {"reward": 1.0}}, "metadata": {"suite": "cli"}},
                "result",
            ),
            ("task-beta__XyZ789", {"accuracy": 0.5, "reward": 0.0}, "reward_json"),
            ("task-gamma__QwE456", 1.0, "reward_txt"),
            # Second trial for task-gamma averaged per task_name
            ("task-gamma__RtY111", 0.0, "reward_txt"),
            (
                "task-delta__UiO222",
                {"results": {"tests": [{"name": "a", "status": "passed"}, {"name": "b", "status": "failed"}]}},
                "ctrf",
            ),
        ],
    )
    assert detect_format(job) == "harbor"
    got = load_eval_run(job)
    assert got["task-alpha"] == EvalScore("task-alpha", 1.0, {"suite": "cli"})
    assert got["task-beta"].score == 0.0
    assert got["task-gamma"].score == 0.5
    assert got["task-delta"].score == 0.5

    # Summary result.json
    summary = tmp_path / "result.json"
    summary.write_text(
        json.dumps(
            {
                "stats": {
                    "evals": {
                        "demo": {
                            "reward_stats": {
                                "reward": {"1.0": ["t1__a1b2c3d"], "0.0": ["t2__e4f5g6h"]},
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert detect_format(summary) == "harbor"
    sgot = load_eval_run(summary)
    assert sgot["t1"].score == 1.0 and sgot["t2"].score == 0.0

    # Standalone CTRF report (skipped tests ignored cleanly)
    ctrf = tmp_path / "ctrf.json"
    ctrf.write_text(
        json.dumps(
            {
                "results": {
                    "tests": [
                        {"name": "test_a", "status": "passed", "suite": "auth"},
                        {"name": "test_b", "status": "failed", "suite": "auth"},
                        {"name": "test_skip", "status": "skipped"},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    assert detect_format(ctrf) == "ctrf"
    cgot = load_eval_run(ctrf)
    assert set(cgot) == {"test_a", "test_b"}
    assert cgot["test_a"] == EvalScore("test_a", 1.0, {"suite": "auth"})
    assert cgot["test_b"].score == 0.0


# ------------------------------------------------------- offline comparison


def test_compare_runs_verdicts_and_strict_pairing(tmp_path):
    # In-memory dict API: 10 wins 0 losses out of 20 -> COMMIT
    base = {f"t{i}": 0.0 for i in range(20)}
    cand = {f"t{i}": (1.0 if i < 10 else 0.0) for i in range(20)}
    d = compare_runs(base, cand, artifact_id="pr-1")
    assert d.verdict == Verdict.COMMIT
    assert d.detail["wins"] == 10 and d.detail["losses"] == 0

    # Reverse: 0 wins 10 losses -> REJECT
    d_rej = compare_runs(cand, base, artifact_id="pr-2")
    assert d_rej.verdict == Verdict.REJECT

    # 4 wins 0 losses -> ABSTAIN (exact McNemar p=0.125)
    cand_thin = {f"t{i}": (1.0 if i < 4 else 0.0) for i in range(20)}
    d_abs = compare_runs(base, cand_thin, artifact_id="pr-3")
    assert d_abs.verdict == Verdict.ABSTAIN_WITH_RECORD

    # Mismatched task IDs refused by default; --intersect pairs and records dropped counts
    cand_missing = {k: v for k, v in cand.items() if k != "t0"}
    cand_missing["extra"] = 1.0
    with pytest.raises(InputError, match="do not match"):
        compare_runs(base, cand_missing)
    d_int = compare_runs(base, cand_missing, intersect=True)
    assert d_int.verdict == Verdict.COMMIT
    assert d_int.detail["pairing"] == {"paired": 19, "only_base": 1, "only_cand": 1}


def test_compare_runs_scope_correct_and_external_tasks_tags(tmp_path):
    """A gain confined to domain=='acme' triggers GateAdapt's SCOPE_CORRECT
    even when the score files themselves carry no tags and tags come from --tasks."""
    tasks_file = _write_jsonl(
        tmp_path / "tasks.jsonl",
        [
            {"id": f"t{i}", "tags": {"domain": "acme" if i < 16 else "nimbus"}}
            for i in range(40)
        ],
    )
    b = _write_jsonl(tmp_path / "base.jsonl", [{"id": f"t{i}", "score": 0.0} for i in range(40)])
    c = _write_jsonl(
        tmp_path / "cand.jsonl",
        [{"id": f"t{i}", "score": 1.0 if i < 12 else 0.0} for i in range(40)],
    )
    d = compare_runs(b, c, tasks=tasks_file)
    assert d.verdict == Verdict.SCOPE_CORRECT
    assert d.detail["narrowed_scope"] == ["and", ["all"], ["eq", "tags.domain", "acme"]]


def test_compare_runs_transfer_probe_and_disjointness():
    """Dev gains that vanish on fresh probe items are rejected as no_transfer;
    overlapping dev and probe IDs are refused."""
    dev_b = {f"d{i}": 0.0 for i in range(24)}
    dev_c = {f"d{i}": (1.0 if i < 12 else 0.0) for i in range(24)}
    probe_b = {f"p{i}": 0.0 for i in range(24)}
    probe_c = {f"p{i}": 0.0 for i in range(24)}

    d = compare_runs(dev_b, dev_c, probe_base=probe_b, probe_cand=probe_c)
    assert d.verdict == Verdict.REJECT
    assert d.detail["caught_by"] == "transfer_probe"
    assert d.detail["probe"]["reason"] == "no_transfer"

    # Overlapping ID between dev and probe is refused by Gate's disjointness check
    with pytest.raises(InputError, match="share"):
        compare_runs(dev_b, dev_c, probe_base=dev_b, probe_cand=dev_c)

    # Unpaired probe argument refused
    with pytest.raises(InputError, match="together"):
        compare_runs(dev_b, dev_c, probe_base=probe_b)


def test_compare_runs_reserve_synthesis_and_ledger(tmp_path, capsys):
    """Offline reserve synthesis resolves an underpowered dev comparison,
    and ledger recording enforces family budgets without fake G3 revocations."""
    dev_b = {f"d{i}": 0.0 for i in range(24)}
    dev_c = {f"d{i}": (1.0 if i < 5 else 0.0) for i in range(24)}  # p=0.0625 -> abstain alone
    res_b = {f"r{i}": 0.0 for i in range(48)}
    res_c = {f"r{i}": (1.0 if i < 24 else 0.0) for i in range(48)}

    ledger = tmp_path / "ledger.jsonl"
    d = compare_runs(
        dev_b,
        dev_c,
        reserve_base=res_b,
        reserve_cand=res_c,
        artifact_id="pr-synth",
        family="f1",
        ledger_path=ledger,
    )
    assert d.verdict == Verdict.COMMIT
    assert abs(d.detail["ci_level"] - 0.975) < 1e-9

    # A second commit on the same ledger must NOT run fake 4-arm probes against pr-synth
    d2 = compare_runs(
        {f"x{i}": 0.0 for i in range(20)},
        {f"x{i}": (1.0 if i < 12 else 0.0) for i in range(20)},
        probe_base={f"xp{i}": 0.0 for i in range(20)},
        probe_cand={f"xp{i}": (1.0 if i < 12 else 0.0) for i in range(20)},
        artifact_id="pr-second",
        family="f1",
        ledger_path=ledger,
    )
    assert d2.verdict == Verdict.COMMIT
    assert "lifecycle" not in d2.detail

    # `gateadapt status` rebuilds both commits cleanly
    assert main(["status", "--ledger", str(ledger), "--json"]) == 0
    states = json.loads(capsys.readouterr().out)
    assert states["pr-synth"]["state"] == "committed"
    assert states["pr-second"]["state"] == "committed"

    # Family alpha budget persists across separate compare_runs calls
    for i in range(2):
        di = compare_runs(
            {f"u{k}": 0.0 for k in range(16)},
            {f"u{k}": 0.0 for k in range(16)},
            artifact_id=f"noop-{i}",
            family="tight",
            wealth=0.05,
            looks=2,
            ledger_path=ledger,
        )
        assert di.verdict == Verdict.ABSTAIN_WITH_RECORD
    exhausted = compare_runs(
        {f"u{k}": 0.0 for k in range(16)},
        {f"u{k}": 1.0 for k in range(16)},
        artifact_id="noop-2",
        family="tight",
        wealth=0.05,
        looks=2,
        ledger_path=ledger,
    )
    assert exhausted.detail.get("reason") == "family_budget_exhausted"


def test_cli_compare_end_to_end_inspect_and_json(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GATEADAPT_DEBUG", raising=False)
    b = _write_inspect_zip(
        tmp_path / "base.eval",
        [{"id": f"t{i}", "scores": {"em": {"value": "I"}}} for i in range(20)],
    )
    c_win = _write_inspect_zip(
        tmp_path / "cand_win.eval",
        [{"id": f"t{i}", "scores": {"em": {"value": "C" if i < 10 else "I"}}} for i in range(20)],
    )
    c_thin = _write_inspect_zip(
        tmp_path / "cand_thin.eval",
        [{"id": f"t{i}", "scores": {"em": {"value": "C" if i < 3 else "I"}}} for i in range(20)],
    )

    assert main(["compare", str(b), str(c_win)]) == 0
    out = capsys.readouterr().out
    assert "verdict: commit" in out and "95% CI:" in out

    assert main(["compare", str(b), str(c_win), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "commit" and payload["artifact_id"] == "cand_win"

    assert main(["compare", str(b), str(c_thin)]) == 3
    capsys.readouterr()
    assert main(["compare", str(b), str(c_thin), "--abstain-ok"]) == 0
    capsys.readouterr()
    assert main(["compare", str(c_win), str(b)]) == 1
    capsys.readouterr()

    # Bad input exits 2 cleanly without traceback
    assert main(["compare", str(tmp_path / "missing.eval"), str(c_win)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("gateadapt: error: ") and "Traceback" not in err


# --------------------------------------------------- external command runner


def test_command_run_outputs_and_errors(tmp_path):
    t = Task(id="t1", tags={"type": "refusal"}, data={"x": 1})

    # JSON {"score": ...}
    s_json = tmp_path / "ok.py"
    s_json.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "print('debug noise line')\n"
        "print(json.dumps({'score': 1.0 if req['config'].get('on') else 0.0}))\n",
        encoding="utf-8",
    )
    fn = command_run([sys.executable, str(s_json)])
    assert fn(t, {"on": True}) == 1.0
    assert fn(t, {"on": False}) == 0.0

    # JSON {"passed": true} and bare float
    s_pass = tmp_path / "pass.py"
    s_pass.write_text("import sys; sys.stdin.read(); print('{\"passed\": true}')\n", encoding="utf-8")
    assert command_run([sys.executable, str(s_pass)])(t, {}) == 1.0

    s_num = tmp_path / "num.py"
    s_num.write_text("import sys; sys.stdin.read(); print('0.75')\n", encoding="utf-8")
    assert command_run([sys.executable, str(s_num)])(t, {}) == 0.75

    # Non-zero exit -> AgentError
    s_fail = tmp_path / "fail.py"
    s_fail.write_text("import sys; sys.stderr.write('kaboom'); sys.exit(2)\n", encoding="utf-8")
    with pytest.raises(AgentError, match="exited 2.*kaboom"):
        command_run([sys.executable, str(s_fail)])(t, {})

    # Timeout -> AgentError
    s_slow = tmp_path / "slow.py"
    s_slow.write_text("import time; time.sleep(5)\n", encoding="utf-8")
    with pytest.raises(AgentError, match="timed out"):
        command_run([sys.executable, str(s_slow)], timeout=0.1)(t, {})

    # Score out of range -> AgentError
    s_oob = tmp_path / "oob.py"
    s_oob.write_text("import sys; sys.stdin.read(); print('1.5')\n", encoding="utf-8")
    with pytest.raises(AgentError, match="outside \\[0, 1\\]"):
        command_run([sys.executable, str(s_oob)])(t, {})


def test_cli_cmd_runner_admit_cache_and_errors(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GATEADAPT_DEBUG", raising=False)
    counter = tmp_path / "calls.txt"
    script = tmp_path / "ext_agent.py"
    script.write_text(
        "import json, sys\n"
        f"open({str(counter)!r}, 'a', encoding='utf-8').write('1\\n')\n"
        "req = json.loads(sys.stdin.read())\n"
        "cfg = req['config']\n"
        "score = 0.0 if cfg.get('always_answer') else 1.0\n"
        "print(json.dumps({'score': score}))\n",
        encoding="utf-8",
    )
    cache = tmp_path / "ep.json"
    cmd = f'"{sys.executable}" "{script}"'
    argv = [
        "admit",
        str(EX / "mutations/always_answer.yaml"),
        "--config", str(EX / "config.yaml"),
        "--tasks", str(EX / "tasks_dev.jsonl"),
        "--cmd", cmd,
        "--draws", "1",
        "--cache", str(cache),
        "--code", str(script),
    ]
    assert main(argv) == 1  # harmful mutation rejects
    capsys.readouterr()
    calls_first = len(counter.read_text(encoding="utf-8").splitlines())
    assert calls_first > 0

    # Second run hits cache: zero new subprocess calls
    assert main(argv) == 1
    capsys.readouterr()
    assert len(counter.read_text(encoding="utf-8").splitlines()) == calls_first

    # Editing the external script with --code invalidates the cache cleanly
    script.write_text(
        "import json, sys\n"
        f"open({str(counter)!r}, 'a', encoding='utf-8').write('1\\n')\n"
        "req = json.loads(sys.stdin.read())\n"
        "cfg = req['config']\n"
        "score = 1.0 if cfg.get('always_answer') else 0.0\n"
        "print(json.dumps({'score': score}))\n",
        encoding="utf-8",
    )
    assert main(argv) == 0  # now commits because code hash invalidated stale scores
    capsys.readouterr()
    assert len(counter.read_text(encoding="utf-8").splitlines()) > calls_first

    # Crashing --cmd exits 4 (never 1 / reject) with one clean line
    crash = tmp_path / "crash.py"
    crash.write_text("import sys; sys.stderr.write('boom'); sys.exit(1)\n", encoding="utf-8")
    rc = main([
        "admit",
        str(EX / "mutations/always_answer.yaml"),
        "--config", str(EX / "config.yaml"),
        "--tasks", str(EX / "tasks_dev.jsonl"),
        "--cmd", f'"{sys.executable}" "{crash}"',
        "--draws", "1",
    ])
    assert rc == 4
    err = capsys.readouterr().err
    assert err.startswith("gateadapt: error: command exited 1") and "Traceback" not in err

    # Nonexistent executable exits 2 (bad input)
    rc_bad = main([
        "admit",
        str(EX / "mutations/always_answer.yaml"),
        "--config", str(EX / "config.yaml"),
        "--tasks", str(EX / "tasks_dev.jsonl"),
        "--cmd", "definitely_not_a_real_binary_xyz",
    ])
    assert rc_bad == 2
    assert "executable not found" in capsys.readouterr().err

    # --run and --cmd are mutually exclusive
    with pytest.raises(SystemExit) as exc:
        main([
            "admit",
            str(EX / "mutations/always_answer.yaml"),
            "--config", str(EX / "config.yaml"),
            "--tasks", str(EX / "tasks_dev.jsonl"),
            "--run", str(EX / "toy_agent.py") + ":run",
            "--cmd", cmd,
        ])
    assert exc.value.code == 2

    # Unclosed quote in --cmd exits 2 (InputError), never 1 (reject)
    rc_quote = main([
        "admit",
        str(EX / "mutations/always_answer.yaml"),
        "--config", str(EX / "config.yaml"),
        "--tasks", str(EX / "tasks_dev.jsonl"),
        "--cmd", 'python "unclosed',
    ])
    assert rc_quote == 2
    assert "invalid --cmd syntax" in capsys.readouterr().err


def test_adapter_edge_cases_utf8_promptfoo_harbor_ctrf_intersect(tmp_path, capsys):
    """Regression pins for Phase 3 adapter fixes:
    - non-UTF-8 JSONL/CSV/JSON exit 2 (InputError), never 1
    - promptfoo string 'false' scores 0.0, not 1.0
    - Harbor preserves __ task names and refuses multi-eval task overlap
    - CTRF rejects --scorer with InputError
    - --intersect records dropped probe/reserve counts in detail['pairing']
    """
    # 1. Non-UTF-8 files raise InputError (CLI exit 2)
    bad_jl = tmp_path / "bad.jsonl"
    bad_jl.write_bytes(b"\xff\xfe\x80\x81\n")
    with pytest.raises(InputError, match="not valid UTF-8"):
        load_eval_run(bad_jl)
    assert main(["compare", str(bad_jl), str(bad_jl)]) == 2
    assert "not valid UTF-8" in capsys.readouterr().err

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_bytes(b"id,score\nt1,\xff\xfe\n")
    with pytest.raises(InputError, match="not valid UTF-8"):
        load_eval_run(bad_csv)

    # 2. promptfoo string "false" / "true"
    pf = _write_promptfoo_json(
        tmp_path / "pf_str.json",
        [
            {"testIdx": 0, "success": "false"},
            {"testIdx": 1, "pass": "false"},
            {"testIdx": 2, "success": "true"},
        ],
    )
    got_pf = load_eval_run(pf)
    assert got_pf["test-0"].score == 0.0
    assert got_pf["test-1"].score == 0.0
    assert got_pf["test-2"].score == 1.0

    # 3. Harbor __ task names preserved; genuine trial hashes still stripped
    harbor_sum = tmp_path / "result.json"
    harbor_sum.write_text(
        json.dumps(
            {
                "stats": {
                    "evals": {
                        "ev1": {
                            "reward_stats": {
                                "reward": {
                                    "1.0": ["suite__task_a", "suite__task_b", "plain__AbC123"],
                                    "0.0": ["suite__task_c"],
                                }
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    got_h = load_eval_run(harbor_sum)
    assert set(got_h) == {"suite__task_a", "suite__task_b", "suite__task_c", "plain"}

    # Harbor multi-eval overlap refused instead of silently averaged
    harbor_dup = tmp_path / "dup_result.json"
    harbor_dup.write_text(
        json.dumps(
            {
                "stats": {
                    "evals": {
                        "ev1": {"reward_stats": {"reward": {"1.0": ["t1__AbC123"]}}},
                        "ev2": {"reward_stats": {"reward": {"0.0": ["t1__XyZ789"]}}},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="multiple stats.evals blocks"):
        load_eval_run(harbor_dup)

    # 4. CTRF rejects --scorer
    ctrf = tmp_path / "ctrf.json"
    ctrf.write_text(
        json.dumps({"results": {"tests": [{"name": "a", "status": "passed"}]}}),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="CTRF format does not support --scorer"):
        load_eval_run(ctrf, scorer="accuracy")

    # 5. --intersect records dropped probe counts in detail['pairing']
    dev_b = {f"d{i}": 0.0 for i in range(16)}
    dev_c = {f"d{i}": 1.0 for i in range(16)}
    pr_b = {f"p{i}": 0.0 for i in range(12)}
    pr_c = {f"p{i}": 1.0 for i in range(10)}  # 2 probe tasks missing in cand
    d = compare_runs(dev_b, dev_c, probe_base=pr_b, probe_cand=pr_c, intersect=True)
    assert d.verdict == Verdict.COMMIT
    assert d.detail["pairing"]["probe"] == {"paired": 10, "only_base": 2, "only_cand": 0}


def test_compare_cli_scope_probe_and_intersect_output(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GATEADAPT_DEBUG", raising=False)
    b = _write_jsonl(
        tmp_path / "b.jsonl",
        [{"id": f"t{i}", "score": 0.0, "tags": {"type": "refusal" if i < 12 else "answer"}} for i in range(24)],
    )
    # Candidate fixes 10/12 refusals, hurts 0 answers; plus one extra unmatched item
    c = _write_jsonl(
        tmp_path / "c.jsonl",
        [{"id": f"t{i}", "score": 1.0 if i < 10 else 0.0, "tags": {"type": "refusal" if i < 12 else "answer"}} for i in range(24)]
        + [{"id": "extra", "score": 1.0, "tags": {"type": "answer"}}],
    )
    # Refused without --intersect
    assert main(["compare", str(b), str(c), "--scope", 'tags.type == "refusal"']) == 2
    capsys.readouterr()

    # Succeeds with --intersect and measures only the 12 in-scope items
    assert main(["compare", str(b), str(c), "--scope", 'tags.type == "refusal"', "--intersect"]) == 0
    out = capsys.readouterr().out
    assert "region: 12/24 items" in out
    assert "pairing: 24 shared" in out

    # Probe failure on CLI exits 1 with transfer_probe reason
    pb = _write_jsonl(tmp_path / "pb.jsonl", [{"id": f"p{i}", "score": 0.0, "tags": {"type": "refusal"}} for i in range(12)])
    pc = _write_jsonl(tmp_path / "pc.jsonl", [{"id": f"p{i}", "score": 0.0, "tags": {"type": "refusal"}} for i in range(12)])
    rc = main([
        "compare", str(b), str(c),
        "--scope", 'tags.type == "refusal"',
        "--probe-base", str(pb), "--probe-cand", str(pc),
        "--intersect",
    ])
    assert rc == 1
    assert "caught by: transfer_probe (no_transfer" in capsys.readouterr().out


def test_adapter_extra_edge_cases(tmp_path):
    # Harbor: --scorer picks named metric; errored trial with no reward raises InputError
    job = _write_harbor_job(
        tmp_path / "h_named",
        [("task-1__AbC1234", {"accuracy": 0.8, "reward": 0.2}, "reward_json")],
    )
    assert load_eval_run(job, scorer="accuracy")["task-1"].score == 0.8

    bad_job = _write_harbor_job(
        tmp_path / "h_err",
        [("task-1__abc", {"task_name": "task-1", "exception_info": {"type": "Timeout"}}, "result")],
    )
    with pytest.raises(InputError, match="trial errored"):
        load_eval_run(bad_job)

    # Promptfoo: duplicate testIdx (e.g. two prompts in one file) refused clearly
    dup_pf = _write_promptfoo_json(
        tmp_path / "dup_pf.json",
        [
            {"testIdx": 0, "promptIdx": 0, "score": 1.0, "success": True},
            {"testIdx": 0, "promptIdx": 1, "score": 0.0, "success": False},
        ],
    )
    with pytest.raises(InputError, match="duplicate task id"):
        load_eval_run(dup_pf)

    # command_run: empty stdout and missing score key raise AgentError
    t = Task(id="t1", tags={}, data={})
    empty = tmp_path / "empty.py"
    empty.write_text("import sys; sys.stdin.read()\n", encoding="utf-8")
    with pytest.raises(AgentError, match="empty stdout"):
        command_run([sys.executable, str(empty)])(t, {})

    nokey = tmp_path / "nokey.py"
    nokey.write_text("import sys; sys.stdin.read(); print('{\"foo\": 1}')\n", encoding="utf-8")
    with pytest.raises(AgentError, match="no 'score' or 'passed'"):
        command_run([sys.executable, str(nokey)])(t, {})

