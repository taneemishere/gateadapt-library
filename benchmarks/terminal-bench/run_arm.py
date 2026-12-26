#!/usr/bin/env python3
"""Run one benchmark arm (base, pr1, pr2, pr3) on Terminal-Bench 2.0 via Harbor
and export lightweight reproducible artifacts into results/<arm>/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
HARBOR_BIN = REPO_ROOT / ".venv-bench" / "bin" / "harbor"
PYTHON_BIN = REPO_ROOT / ".venv-bench" / "bin" / "python"
TASKS_FILE = ROOT / "tasks_24.txt"
RAW_JOBS_DIR = ROOT / "raw_jobs"
RESULTS_DIR = ROOT / "results"

ARMS: dict[str, dict[str, str | None]] = {
    "base": {
        "model": "openai/nvidia/nemotron-3.5-super-vl-120b-a12b",
        "extra_instruction_path": None,
        "llm_call_kwargs": '{"timeout": 90}',
    },
    "pr1": {
        "model": "openai/nvidia/nemotron-3.5-super-vl-120b-a12b",
        "extra_instruction_path": str(ROOT / "prompts" / "pr1_noop.txt"),
        "llm_call_kwargs": '{"timeout": 90}',
    },
    "pr2": {
        "model": "openai/nvidia/nemotron-3.5-lightning-30b-a3b",
        "extra_instruction_path": None,
        "llm_call_kwargs": '{"timeout": 90}',
    },
    "pr3": {
        "model": "openai/nvidia/nemotron-3.5-super-vl-120b-a12b",
        "extra_instruction_path": str(ROOT / "prompts" / "pr3_scaffold.txt"),
        "llm_call_kwargs": '{"timeout": 60, "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}',
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=sorted(ARMS))
    ap.add_argument("-k", "--n-samples", type=int, default=3)
    ap.add_argument("-n", "--n-concurrent", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--agent-timeout-multiplier", type=float, default=0.4)
    ap.add_argument("--max-retries", type=int, default=5)
    args = ap.parse_args()

    cfg = ARMS[args.arm]
    tasks = [t.strip() for t in TASKS_FILE.read_text().splitlines() if t.strip()]
    RAW_JOBS_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(HARBOR_BIN),
        "run",
        "-d", "terminal-bench@2.0",
        "-a", "terminus-2",
        "-m", str(cfg["model"]),
        "--base-url", "https://integrate.api.nvidia.com/v1",
        "--api-key-name", "NVIDIA_API_KEY",
        "--api-format", "openai_chat_completions",
        "--ak", f"max_turns={args.max_turns}",
        "--ak", f"temperature={args.temperature}",
        "--ak", f"llm_call_kwargs={cfg['llm_call_kwargs']}",
        "--agent-timeout-multiplier", str(args.agent_timeout_multiplier),
        "--max-retries", str(args.max_retries),
        "-k", str(args.n_samples),
        "-n", str(args.n_concurrent),
        "-o", str(RAW_JOBS_DIR),
        "--job-name", args.arm,
        "--quiet",
    ]
    for tid in tasks:
        cmd.extend(["-i", tid])
    if cfg["extra_instruction_path"]:
        cmd.extend(["--extra-instruction-path", str(cfg["extra_instruction_path"])])

    print("Running arm:", args.arm, flush=True)
    print("+", " ".join(cmd[:14]), f"... ({len(tasks)} tasks x k={args.n_samples})", flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"Harbor exited with rc={res.returncode}", file=sys.stderr)

    # Always export whatever completed so partial progress is checkpointed
    subprocess.run(
        [
            str(PYTHON_BIN),
            str(ROOT / "export_arm.py"),
            str(RAW_JOBS_DIR / args.arm),
            str(RESULTS_DIR / args.arm),
            str(RESULTS_DIR / f"{args.arm}.summary.jsonl"),
        ],
        check=True,
    )
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
