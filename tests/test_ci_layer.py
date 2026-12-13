"""Tests for the CI product layer: --workers parallelism, JSON/Markdown/JUnit
formatters, CLI reporting flags, and the composite GitHub Action."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from conftest import BASE_CFG, make_tasks, scripted_run

from gateadapt import (
    Gate,
    Mutation,
    Task,
    Verdict,
    compare_runs,
    format_json,
    format_junit,
    format_markdown,
)
from gateadapt.cli import main
from gateadapt.errors import AgentError, InputError
from gateadapt.llm import RateLimiter

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"


# ------------------------------------------------------- parallel execution


def test_workers_is_bit_for_bit_identical_to_sequential(tmp_path):
    """Multi-draw admission and G3 conditional probes must produce the exact
    same slot assignments, stats, and flipped task ids under --workers 6."""
    dev = make_tasks(48, prefix="d")
    probe = make_tasks(48, prefix="p", fresh=True)
    m_a = Mutation(id="pair-a", patch={"needs_pair.a": True}, scope="all")
    m_b = Mutation(id="pair-b", patch={"needs_pair.b": True}, scope="all")

    g1 = Gate(run=scripted_run(), dev=dev, probe=probe, draws=5, seed=7, workers=1)
    g6 = Gate(run=scripted_run(), dev=dev, probe=probe, draws=5, seed=7, workers=6)

    d1a, d6a = g1.admit(dict(BASE_CFG), m_a), g6.admit(dict(BASE_CFG), m_a)
    d1b, d6b = g1.admit(dict(BASE_CFG), m_b), g6.admit(dict(BASE_CFG), m_b)

    assert d1a.to_dict() == d6a.to_dict()
    assert d1b.to_dict() == d6b.to_dict()
    assert d6b.verdict == Verdict.COMMIT
    assert any(e["event"] == "promote" for e in d6b.detail.get("lifecycle", []))


def test_workers_actually_runs_in_parallel_and_caches_safely(tmp_path):
    """Sleeping tasks run concurrently under workers=8, cache saves cleanly,
    and a second run makes zero calls."""
    tasks = [Task(id=f"t{i}", tags={}, data={}) for i in range(16)]
    lock = threading.Lock()
    calls = 0

    def slow_run(t, cfg):
        nonlocal calls
        time.sleep(0.03)
        with lock:
            calls += 1
        return 1.0 if cfg.get("on") else 0.0

    cache = tmp_path / "ep.json"
    mut = Mutation(id="m", patch={"on": True}, scope="all")

    t0 = time.monotonic()
    g = Gate(run=slow_run, dev=tasks, draws=1, workers=8, cache_path=str(cache), name="slow")
    d = g.admit({}, mut)
    elapsed = time.monotonic() - t0

    assert d.verdict == Verdict.COMMIT
    # 16 tasks * 2 arms * 0.03s = 0.96s sequential; with 8 workers ~0.12-0.25s
    assert elapsed < 0.65, f"workers=8 did not parallelize (took {elapsed:.2f}s)"
    assert calls == 32

    # Rerun from cache: zero fresh calls, same verdict
    calls_before = calls
    g2 = Gate(run=slow_run, dev=tasks, draws=1, workers=8, cache_path=str(cache), name="slow")
    d2 = g2.admit({}, mut)
    assert d2.verdict == Verdict.COMMIT
    assert calls == calls_before


def test_workers_error_flushes_and_validation(tmp_path):
    with pytest.raises(InputError, match="workers"):
        Gate(run=lambda t, c: 0.0, dev=[Task(id="t0")], workers=0)

    tasks = [Task(id=f"t{i}", tags={}, data={}) for i in range(12)]
    cache = tmp_path / "partial.json"

    def flaky(t, cfg):
        if t.id == "t7":
            raise RuntimeError("boom on t7")
        return 0.5

    g = Gate(run=flaky, dev=tasks, draws=1, workers=4, cache_path=str(cache), name="flaky")
    with pytest.raises(AgentError, match="boom on t7"):
        g.admit({}, Mutation(id="m", patch={"x": 1}, scope="all"))


def test_rate_limiter_is_thread_safe():
    """Concurrent threads sharing one RateLimiter must reserve distinct slots
    rather than firing a simultaneous burst."""
    rl = RateLimiter(max_rpm=1200)  # 0.05s interval
    times: list[float] = []
    lock = threading.Lock()

    def worker():
        rl.wait()
        with lock:
            times.append(time.monotonic())

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    times.sort()
    # 5 permits at 0.05s spacing span at least ~4 * 0.05s = 0.20s (allow minor timer jitter)
    assert times[-1] - times[0] >= 0.16, times


# ------------------------------------------------------- formatters


def test_format_markdown_and_flipped_tasks():
    base = {f"t{i}": 0.0 for i in range(20)}
    cand = {f"t{i}": (1.0 if i < 12 else 0.0) for i in range(20)}
    d = compare_runs(base, cand, artifact_id="pr-42")
    assert d.detail["flipped"]["wins"][:3] == ["t0", "t1", "t10"]
    assert len(d.detail["flipped"]["wins"]) == 10  # capped at 10

    md = format_markdown(d, title="PR #42", marker="gateadapt-comment:default")
    assert md.startswith("<!-- gateadapt-comment:default -->")
    assert "### PR #42" in md
    assert "| `pr-42` | **COMMIT**" in md
    assert "95%" in md
    assert "flipped tasks: wins:" in md
    assert "(+2 more)" in md


def test_format_junit_covers_commit_reject_abstain():
    base = {f"t{i}": 0.0 for i in range(20)}
    d_ok = compare_runs(base, {f"t{i}": (1.0 if i < 10 else 0.0) for i in range(20)}, artifact_id="ok")
    d_bad = compare_runs({f"t{i}": 1.0 for i in range(20)}, {f"t{i}": (0.0 if i < 10 else 1.0) for i in range(20)}, artifact_id="bad")
    d_abs = compare_runs(base, {f"t{i}": (1.0 if i < 3 else 0.0) for i in range(20)}, artifact_id="abs")

    xml_str = format_junit([d_ok, d_bad, d_abs], suite_name="gateadapt.test")
    root = ET.fromstring(xml_str)
    suite = root.find("testsuite")
    assert suite is not None
    assert suite.attrib["tests"] == "3"
    assert suite.attrib["failures"] == "1"
    assert suite.attrib["skipped"] == "1"

    cases = {tc.attrib["name"]: tc for tc in suite.findall("testcase")}
    assert cases["ok"].find("failure") is None and cases["ok"].find("skipped") is None
    assert cases["bad"].find("failure") is not None
    assert cases["abs"].find("skipped") is not None
    assert "verdict=COMMIT" in (cases["ok"].findtext("system-out") or "")


def test_format_json_single_and_multi():
    base = {f"t{i}": 0.0 for i in range(20)}
    cand = {f"t{i}": (1.0 if i < 10 else 0.0) for i in range(20)}
    d = compare_runs(base, cand, artifact_id="single")
    one = json.loads(format_json(d))
    assert one["artifact_id"] == "single" and one["verdict"] == "commit"

    many = json.loads(format_json([d], extra={"deferred": []}))
    assert len(many["decisions"]) == 1 and many["deferred"] == []


# ------------------------------------------------------- CLI flags


def test_cli_report_flags_across_commands(tmp_path, capsys):
    toy = [
        "--config", str(EX / "config.yaml"),
        "--tasks", str(EX / "tasks_dev.jsonl"),
        "--probe", str(EX / "tasks_probe.jsonl"),
        "--run", str(EX / "toy_agent.py") + ":run",
    ]
    junit_p = tmp_path / "out/admit.xml"
    md_p = tmp_path / "out/admit.md"
    ledger = tmp_path / "ledger.jsonl"

    # admit: --json + --junit + --summary-file + --workers 4
    rc = main([
        "admit", str(EX / "mutations/refusal_contract.yaml"), *toy,
        "--reserve", str(EX / "tasks_reserve.jsonl"),
        "--ledger", str(ledger), "--workers", "4",
        "--json", "--junit", str(junit_p), "--summary-file", str(md_p),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "commit"
    assert ET.fromstring(junit_p.read_text(encoding="utf-8")).find("testsuite").attrib["failures"] == "0"
    assert "**COMMIT**" in md_p.read_text(encoding="utf-8") and "97.5%" in md_p.read_text(encoding="utf-8")

    # admit: --markdown stdout
    rc = main(["admit", str(EX / "mutations/always_answer.yaml"), *toy, "--markdown"])
    assert rc == 1
    assert "**REJECT**" in capsys.readouterr().out

    # sequence: --json and --markdown
    seq_junit = tmp_path / "seq.xml"
    rc = main([
        "sequence",
        str(EX / "mutations/needs_pair_a.yaml"),
        str(EX / "mutations/needs_pair_b.yaml"),
        *toy, "--workers", "4", "--json", "--junit", str(seq_junit),
    ])
    assert rc == 0
    sdata = json.loads(capsys.readouterr().out)
    assert len(sdata["decisions"]) == 2
    assert ET.fromstring(seq_junit.read_text(encoding="utf-8")).find("testsuite").attrib["tests"] == "2"

    # audit: --markdown + --junit
    aud_junit = tmp_path / "aud.xml"
    rc = main([
        "audit",
        "--config", str(EX / "config.yaml"),
        "--tasks", str(EX / "tasks_probe.jsonl"),
        "--run", str(EX / "toy_agent.py") + ":run",
        "--ledger", str(ledger), "--workers", "2",
        "--markdown", "--junit", str(aud_junit),
    ])
    assert rc == 0
    assert "**KEPT**" in capsys.readouterr().out
    assert ET.fromstring(aud_junit.read_text(encoding="utf-8")).find("testsuite").attrib["failures"] == "0"

    # --json and --markdown are mutually exclusive
    with pytest.raises(SystemExit) as exc:
        main(["admit", str(EX / "mutations/always_answer.yaml"), *toy, "--json", "--markdown"])
    assert exc.value.code == 2

    # --workers 0 exits 2 cleanly
    rc_bad = main(["admit", str(EX / "mutations/always_answer.yaml"), *toy, "--workers", "0"])
    assert rc_bad == 2
    assert "workers" in capsys.readouterr().err


# ------------------------------------------------------- GitHub Action


def test_github_action_yaml_and_runner_script(tmp_path):
    action_path = ROOT / "action.yml"
    if not action_path.is_file():
        pytest.skip("action.yml not present outside repo root")
    action = yaml.safe_load(action_path.read_text(encoding="utf-8"))
    assert action["runs"]["using"] == "composite"
    inputs = set(action["inputs"])
    outputs = set(action["outputs"])
    assert {"mode", "baseline", "candidate", "mutation", "fail-on-abstain", "comment"} <= inputs
    assert {"verdict", "exit-code", "diff", "p-value", "markdown-path"} <= outputs

    # Extract and execute the Python runner block inside the "Run GateAdapt" step
    run_step = next(s for s in action["runs"]["steps"] if s.get("id") == "gate")
    script = run_step["run"]
    py_body = script.split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    # Dedent the embedded script
    import textwrap

    py_code = textwrap.dedent(py_body)

    base = tmp_path / "b.jsonl"
    cand = tmp_path / "c.jsonl"
    base.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 0.0}) for i in range(20)) + "\n", encoding="utf-8")
    cand.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 1.0 if i < 10 else 0.0}) for i in range(20)) + "\n", encoding="utf-8")
    gh_out = tmp_path / "gh_out.txt"
    gh_sum = tmp_path / "gh_sum.md"
    junit_out = tmp_path / "act.xml"

    env = dict(
        os.environ,
        GA_MODE="compare",
        GA_BASELINE=str(base),
        GA_CANDIDATE=str(cand),
        GA_ID="pr-action-test",
        GA_JUNIT_PATH=str(junit_out),
        GA_COMMENT_ID="test-cid",
        GITHUB_OUTPUT=str(gh_out),
        GITHUB_STEP_SUMMARY=str(gh_sum),
    )
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-c", py_code], env=env, capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr

    out_kv = dict(line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines() if "=" in line)
    assert out_kv["verdict"] == "commit"
    assert out_kv["exit_code"] == "0"
    assert out_kv["diff"] == "+0.5000"
    assert Path(out_kv["markdown_path"]).is_file()
    assert "**COMMIT**" in gh_sum.read_text(encoding="utf-8")
    assert ET.fromstring(junit_out.read_text(encoding="utf-8")).find("testsuite").attrib["failures"] == "0"
