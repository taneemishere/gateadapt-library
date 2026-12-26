#!/usr/bin/env python3
"""Reproduce all GateAdapt v0.8.0 comparisons and PR 4 concurrent ledger replay
against the committed lightweight Terminal-Bench 2.0 Harbor result directories.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
GATEADAPT_BIN = REPO_ROOT / ".venv-bench" / "bin" / "gateadapt"
if not GATEADAPT_BIN.is_file():
    sibling = Path(sys.executable).parent / "gateadapt"
    GATEADAPT_BIN = sibling if sibling.is_file() else Path(shutil.which("gateadapt") or "gateadapt")

RESULTS = ROOT / "results"
OUT_JSON = RESULTS / "comparisons.json"


VALID_VERDICT_EXIT_CODES = {0, 1, 3}


def _portable(value: object, extra_prefixes: dict[str, str] | None = None) -> object:
    prefixes = {f"{REPO_ROOT}/": "", f"{REPO_ROOT.resolve()}/": ""}
    if extra_prefixes:
        prefixes.update(extra_prefixes)
    if isinstance(value, str):
        out = value
        for old, new in prefixes.items():
            out = out.replace(old, new)
        return out
    if isinstance(value, list):
        return [_portable(v, extra_prefixes) for v in value]
    if isinstance(value, dict):
        return {k: _portable(v, extra_prefixes) for k, v in value.items()}
    return value


def run_cmd(cmd: list[str], extra_prefixes: dict[str, str] | None = None) -> dict[str, object]:
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8")
    if res.returncode not in VALID_VERDICT_EXIT_CODES:
        raise RuntimeError(
            f"gateadapt command failed with exit code {res.returncode}: "
            f"{' '.join(cmd)}\nstdout: {res.stdout.strip()}\nstderr: {res.stderr.strip()}"
        )
    try:
        parsed = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"gateadapt returned non-JSON output (exit {res.returncode}): "
            f"{' '.join(cmd)}\nstdout: {res.stdout.strip()}\nstderr: {res.stderr.strip()}"
        ) from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from gateadapt, got {type(parsed).__name__}")
    portable_cmd = ["gateadapt", *[_portable(c, extra_prefixes) for c in cmd[1:]]]
    return {
        "cmd": portable_cmd,
        "exit_code": res.returncode,
        "output": _portable(parsed, extra_prefixes),
        "stderr": res.stderr.strip() or None,
    }


def make_single_trial_dir(arm_dir: Path, trial_idx: int, dest: Path) -> None:
    """Create a temporary k=1 Harbor job dir picking the trial_idx-th trial per task."""
    dest.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, list[Path]] = {}
    for d in sorted(p for p in arm_dir.iterdir() if p.is_dir() and (p / "result.json").is_file()):
        task = json.loads((d / "result.json").read_text(encoding="utf-8"))["task_name"]
        by_task.setdefault(task, []).append(d)
    for _task, dirs in sorted(by_task.items()):
        src = dirs[trial_idx]
        target = dest / src.name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "result.json", target / "result.json")


def main() -> int:
    ga = str(GATEADAPT_BIN)
    base = str(RESULTS / "base")
    pr1 = str(RESULTS / "pr1")
    pr2 = str(RESULTS / "pr2")
    pr3 = str(RESULTS / "pr3")

    report: dict[str, object] = {}

    # 1. PR 1: noisy / no-op prompt tweak
    report["pr1_base_vs_pr1_k3"] = run_cmd([ga, "compare", base, pr1, "--pass-k", "3", "--json"])
    report["pr1_reversed_pr1_vs_base_k3"] = run_cmd([ga, "compare", pr1, base, "--pass-k", "3", "--json"])

    # 2. PR 2: cheaper/faster NIM model swap (non-inferiority + guardrails)
    report["pr2_ni_margin_003_k3"] = run_cmd([
        ga, "compare", base, pr2,
        "--mode", "non-inferior", "--margin", "0.03",
        "--max-cost", "0.03", "--max-p95-latency-ms", "500000",
        "--pass-k", "3", "--json",
    ])

    # 3. PR 3: real scaffold + enable_thinking=false improvement
    report["pr3_superiority_k3"] = run_cmd([ga, "compare", base, pr3, "--pass-k", "3", "--json"])
    report["pr3_superiority_strict_cost_guardrail_k3"] = run_cmd([
        ga, "compare", base, pr3, "--pass-k", "3", "--max-cost", "0.06", "--json",
    ])
    report["pr3_ni_margin_003_k3"] = run_cmd([
        ga, "compare", base, pr3,
        "--mode", "non-inferior", "--margin", "0.03",
        "--max-p95-latency-ms", "400000",
        "--pass-k", "3", "--json",
    ])

    # Single-trial (k=1) binary non-inferiority demonstration on real trial-1 slice
    with tempfile.TemporaryDirectory() as tmp:
        t_base = Path(tmp) / "base_t1"
        t_pr3 = Path(tmp) / "pr3_t1"
        make_single_trial_dir(RESULTS / "base", 1, t_base)
        make_single_trial_dir(RESULTS / "pr3", 1, t_pr3)
        tmp_prefixes = {f"{tmp}/": "<tmp>/", f"{Path(tmp).resolve()}/": "<tmp>/"}
        report["pr3_ni_margin_003_k1_trial1"] = run_cmd([
            ga, "compare", str(t_base), str(t_pr3),
            "--mode", "non-inferior", "--margin", "0.03",
            "--max-p95-latency-ms", "400000",
            "--json",
        ], extra_prefixes=tmp_prefixes)

    # 4. PR 4: concurrent PR read-only ledger replay + merge-order refusal
    # Three concurrent PRs evaluated against the same main ledger in shared
    # family `prompt-tuning` (wealth=0.09, looks=1 -> 0.045 alpha spend per PR).
    # PR #101 and #102 (two noisy prompt tweaks) each spend 0.045 (exhausting
    # the 0.09 family wealth), so PR #103 (which provisionally COMMITted at
    # p=0.0391 < 0.045 against main) is REFUSED (exit 1) at merge time.
    ledger_demo = RESULTS / "ledger_demo"
    if ledger_demo.exists():
        shutil.rmtree(ledger_demo)
    frag_dir = ledger_demo / "ledger.d"
    frag_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = ledger_demo / "ledger.jsonl"
    ledger_path.write_text("", encoding="utf-8")

    pr4_frag1 = run_cmd([
        ga, "compare", base, pr1,
        "--id", "pr1-noop-prompt-a",
        "--family", "prompt-tuning",
        "--alpha", "0.05", "--wealth", "0.09", "--looks", "1",
        "--pass-k", "3",
        "--ledger", str(ledger_path),
        "--ledger-read-only",
        "--fragment-dir", str(frag_dir),
        "--pr-number", "101",
        "--json",
    ])
    pr4_frag2 = run_cmd([
        ga, "compare", pr1, base,
        "--id", "pr1-noop-prompt-b",
        "--family", "prompt-tuning",
        "--alpha", "0.05", "--wealth", "0.09", "--looks", "1",
        "--pass-k", "3",
        "--ledger", str(ledger_path),
        "--ledger-read-only",
        "--fragment-dir", str(frag_dir),
        "--pr-number", "102",
        "--json",
    ])
    pr4_frag3 = run_cmd([
        ga, "compare", base, pr3,
        "--id", "pr3-scaffold",
        "--family", "prompt-tuning",
        "--alpha", "0.05", "--wealth", "0.09", "--looks", "1",
        "--pass-k", "3",
        "--ledger", str(ledger_path),
        "--ledger-read-only",
        "--fragment-dir", str(frag_dir),
        "--pr-number", "103",
        "--json",
    ])
    frag_files = sorted(str(p) for p in frag_dir.glob("*.json"))
    pr4_merge = run_cmd([
        ga, "ledger", "merge",
        "--ledger", str(ledger_path),
        "--wealth", "0.09",
        *frag_files,
        "--json",
    ])

    report["pr4_ledger_replay"] = {
        "pr101_fragment_eval": pr4_frag1,
        "pr102_fragment_eval": pr4_frag2,
        "pr103_fragment_eval": pr4_frag3,
        "fragments": [Path(f).name for f in frag_files],
        "merge_result": pr4_merge,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    for k, v in report.items():
        if k == "pr4_ledger_replay":
            mr = v["merge_result"]  # type: ignore[index]
            print(f"  {k}: merge exit={mr['exit_code']} out={mr['output']}")
        else:
            out = v["output"]  # type: ignore[index]
            verdict = out.get("verdict") if isinstance(out, dict) else "?"
            det = out.get("detail", {}) if isinstance(out, dict) else {}
            print(f"  {k}: exit={v['exit_code']} verdict={verdict} diff={det.get('diff')} p={det.get('p')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
