#!/usr/bin/env python3
"""Export a Harbor job directory to lightweight GateAdapt-compatible result.json files + summary JSONL.

Strips giant trajectories and container stdout logs, keeps verifier rewards, real
agent duration_sec, token usage, exception_type, task tags, and transparent
reference token-priced cost_usd.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import tomllib

TASKS_ROOT = Path("/tmp/tb2-tasks")

# Transparent reference token pricing ($/1M input, $/1M output) since NVIDIA NIM
# does not return cost_usd in OpenAI-compatible usage responses.
TOKEN_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "nvidia/nemotron-3.5-super-vl-120b-a12b": (0.60, 2.40),
    "nvidia/nemotron-3.5-lightning-30b-a3b": (0.15, 0.60),
}


def parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def compute_cost(model_name: str, in_tok: int, out_tok: int) -> float:
    clean = model_name.removeprefix("openai/").removeprefix("private/")
    in_rate, out_rate = TOKEN_PRICING_PER_1M.get(clean, (0.60, 2.40))
    return round((in_tok * in_rate + out_tok * out_rate) / 1_000_000.0, 6)


def load_task_meta(task_name: str) -> dict[str, object]:
    toml_path = TASKS_ROOT / task_name / "task.toml"
    if not toml_path.is_file():
        return {}
    meta = tomllib.loads(toml_path.read_text()).get("metadata") or {}
    return {
        "category": meta.get("category"),
        "difficulty": meta.get("difficulty"),
        "tags": meta.get("tags") or [],
    }


def main() -> int:
    if len(sys.argv) != 4:
        print("Usage: export_arm.py <raw_job_dir> <out_results_dir> <out_summary_jsonl>", file=sys.stderr)
        return 2

    raw_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    summary_path = Path(sys.argv[3])
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    trial_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir() and (p / "result.json").is_file())
    rows: list[dict[str, object]] = []

    for tdir in trial_dirs:
        raw = json.loads((tdir / "result.json").read_text())
        task_name = raw.get("task_name") or tdir.name.split("__")[0]
        model_name = ((raw.get("config") or {}).get("agent") or {}).get("model_name") or ""
        ae = raw.get("agent_execution") or {}
        t0 = parse_ts(ae.get("started_at")) or parse_ts(raw.get("started_at"))
        t1 = parse_ts(ae.get("finished_at")) or parse_ts(raw.get("finished_at"))
        duration_sec = round(max(0.0, (t1 - t0).total_seconds()), 3) if (t0 and t1) else 0.0

        ar = raw.get("agent_result") or {}
        in_tok = int(ar.get("n_input_tokens") or 0)
        cache_tok = int(ar.get("n_cache_tokens") or 0)
        out_tok = int(ar.get("n_output_tokens") or 0)
        cost_usd = compute_cost(model_name, in_tok, out_tok)

        vr = raw.get("verifier_result") or {}
        rewards = vr.get("rewards")
        if rewards is None:
            rewards = {"reward": 0.0}
        reward_val = float(rewards.get("reward", 0.0))

        exc_info = raw.get("exception_info") or {}
        exc_type = exc_info.get("exception_type") if isinstance(exc_info, dict) else None
        n_episodes = ((ar.get("metadata") or {}).get("n_episodes")) if isinstance(ar, dict) else None

        meta = load_task_meta(task_name)
        tags = list(meta.get("tags") or [])
        if meta.get("category") and meta["category"] not in tags:
            tags.append(str(meta["category"]))
        if meta.get("difficulty") and meta["difficulty"] not in tags:
            tags.append(str(meta["difficulty"]))

        slim = {
            "trial_name": raw.get("trial_name") or tdir.name,
            "task_name": task_name,
            "model_name": model_name,
            "duration_sec": duration_sec,
            "cost_usd": cost_usd,
            "verifier_result": {"rewards": rewards},
            "exception_type": exc_type,
            "usage": {
                "input_tokens": in_tok,
                "cache_tokens": cache_tok,
                "output_tokens": out_tok,
                "n_episodes": n_episodes,
            },
            "tags": tags,
        }

        dest = out_dir / tdir.name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "result.json").write_text(json.dumps(slim, indent=2) + "\n")

        rows.append(
            {
                "trial": slim["trial_name"],
                "task": task_name,
                "model": model_name,
                "reward": reward_val,
                "duration_sec": duration_sec,
                "cost_usd": cost_usd,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "n_episodes": n_episodes,
                "exception_type": exc_type,
                "category": meta.get("category"),
                "difficulty": meta.get("difficulty"),
            }
        )

    summary_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = len(rows)
    passed = sum(1 for r in rows if float(r["reward"]) >= 0.5)
    mean_dur = sum(float(r["duration_sec"]) for r in rows) / max(1, n)
    mean_cost = sum(float(r["cost_usd"]) for r in rows) / max(1, n)
    print(
        f"Exported {n} trials -> {out_dir} "
        f"(pass={passed}/{n} [{100*passed/max(1,n):.1f}%], "
        f"mean_dur={mean_dur:.1f}s, mean_cost=${mean_cost:.5f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
