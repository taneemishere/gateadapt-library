#!/usr/bin/env python3
"""Pre-build all 24 Terminal-Bench 2.0 Docker images locally using mirror.gcr.io base images.

Avoids anonymous Docker Hub 429 rate limits on shared cloud IPs by pulling base
images from mirror.gcr.io/library/* and tagging them locally before running
`docker build` on each task's environment/Dockerfile.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import tomllib

BASE_IMAGES = [
    "ubuntu:24.04",
    "python:3.13-slim-bookworm",
    "python:3.11-slim",
]

TASKS_ROOT = Path("/tmp/tb2-tasks")
TASKS_FILE = Path(__file__).resolve().parent / "tasks_24.txt"


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True)


def image_exists(tag: str) -> bool:
    res = subprocess.run(
        ["docker", "image", "inspect", tag],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0


def main() -> int:
    if not TASKS_ROOT.is_dir():
        print(f"Missing {TASKS_ROOT}; clone terminal-bench-2 first.", file=sys.stderr)
        return 1

    for img in BASE_IMAGES:
        if image_exists(img):
            print(f"[base] {img} already present", flush=True)
            continue
        mirror = f"mirror.gcr.io/library/{img}"
        run(["docker", "pull", mirror])
        run(["docker", "tag", mirror, img])

    tasks = [t.strip() for t in TASKS_FILE.read_text().splitlines() if t.strip()]
    failed: list[str] = []
    for i, tid in enumerate(tasks, 1):
        tdir = TASKS_ROOT / tid
        toml = tomllib.loads((tdir / "task.toml").read_text())
        target_tag = toml["environment"]["docker_image"]
        if image_exists(target_tag):
            print(f"[{i:2d}/{len(tasks)}] {tid}: {target_tag} already built", flush=True)
            continue
        print(f"[{i:2d}/{len(tasks)}] Building {tid} -> {target_tag}", flush=True)
        res = subprocess.run(
            ["docker", "build", "-t", target_tag, str(tdir / "environment")],
            text=True,
        )
        if res.returncode != 0:
            print(f"[WARN] {tid} local build failed (rc={res.returncode}); falling back to docker pull {target_tag}", flush=True)
            pull = subprocess.run(["docker", "pull", target_tag], text=True)
            if pull.returncode != 0:
                print(f"[FAIL] {tid} build and pull both failed", file=sys.stderr, flush=True)
                failed.append(tid)

    if failed:
        print(f"FAILED ({len(failed)}): {failed}", file=sys.stderr)
        return 1
    print(f"All {len(tasks)} task images ready.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
