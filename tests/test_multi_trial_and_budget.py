"""Tests for v0.8 multi-trial-per-case statistics, adapters, and --budget-usd."""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

import pytest

from gateadapt import (
    Gate,
    Mutation,
    Task,
    Verdict,
    compare_runs,
    eval_pair_trials,
    format_json,
    format_markdown,
    load_eval_run,
    pass_at_k,
    pass_power_k,
    sign_flip_ci,
    sign_flip_p,
)
from gateadapt.cli import main as cli_main
from gateadapt.errors import AgentError, InputError


def _tasks(n: int) -> list[Task]:
    return [Task(id=f"t{i}", tags={"kind": "qa"}) for i in range(n)]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Exact sign-flip permutation test & small-panel calibration
# ---------------------------------------------------------------------------


def test_sign_flip_p_matches_bruteforce_exact():
    diffs = [0.2, 0.4, -0.1, 0.3, 0.5, 0.2, 0.1, 0.3]
    obs = abs(sum(diffs))
    total = 1 << len(diffs)
    ge = 0
    for mask in range(total):
        s = sum(d if (mask >> i) & 1 else -d for i, d in enumerate(diffs))
        if abs(s) >= obs - 1e-12:
            ge += 1
    expected = ge / total
    assert sign_flip_p(diffs) == pytest.approx(expected, abs=1e-12)


def test_sign_flip_ci_agrees_with_sign_flip_p_exact_and_mc():
    # Exact branch (n <= 20)
    pos = [0.4, 0.3, 0.5, 0.2, 0.4, 0.3, 0.5, 0.2]
    assert sign_flip_p(pos) < 0.05
    lo, hi = sign_flip_ci(pos, level=0.95)
    assert lo > 0.0 and hi >= sum(pos) / len(pos)

    ambig = [0.2, -0.2, 0.1, -0.1, 0.3, -0.1, 0.0, 0.1]
    assert sign_flip_p(ambig) >= 0.05
    lo, hi = sign_flip_ci(ambig, level=0.95)
    assert lo <= 0.0 <= hi

    # Monte Carlo branch (n > 20)
    big_pos = [0.25 + (i % 3) * 0.05 for i in range(25)]
    assert sign_flip_p(big_pos) < 0.05
    lo_b, hi_b = sign_flip_ci(big_pos, level=0.95)
    assert lo_b > 0.0 and hi_b > lo_b


def test_sign_flip_small_panel_null_calibration():
    """Exact sign-flip on n=10 tasks x 5 trials never exceeds nominal alpha/2 under H0."""
    rng = random.Random(42)
    alpha = 0.05
    false_commits = 0
    n_sims = 600
    for _ in range(n_sims):
        # Symmetric per-task mean diffs from 5 clustered binary trials under H0
        diffs = []
        for _task in range(10):
            p_task = rng.uniform(0.15, 0.85)
            base_mean = sum(1.0 if rng.random() < p_task else 0.0 for _ in range(5)) / 5.0
            cand_mean = sum(1.0 if rng.random() < p_task else 0.0 for _ in range(5)) / 5.0
            diffs.append(cand_mean - base_mean)
        if sum(diffs) > 0 and sign_flip_p(diffs) < alpha:
            false_commits += 1
    # Nominal one-sided commit rate is alpha/2 = 0.025; allow tiny MC slack
    assert false_commits / n_sims <= 0.035


def test_trials_never_inflate_effective_sample_size():
    """4 tasks x 10 trials must keep n=4 (p=0.125, ABSTAIN), never n=40."""
    tasks = _tasks(4)
    res = eval_pair_trials(
        tasks,
        lambda _t: ([0.0] * 10, [1.0] * 10),
    )
    assert res.n == 4
    assert res.clustered is True
    assert res.trials_info["total_trials"] == 40
    assert res.p == pytest.approx(2.0 / 16.0, abs=1e-12)  # 0.125 > 0.05

    # Through Gate (even with min_n=4): 4 tasks with 10 trials still abstains
    mut = Mutation(id="m_4x10", kind="prompt", patch={"on": True}, scope="all")
    gate = Gate(
        run=lambda _t, cfg: 1.0 if cfg.get("on") else 0.0,
        dev=tasks,
        trials=10,
        min_n=4,
    )
    d = gate.admit({}, mut)
    assert d.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d.detail["region_n"] == 4
    assert d.detail["trials"]["total_trials"] == 40


def test_multi_trial_non_inferiority_uses_task_count():
    """Non-inferiority on multi-trial data uses n tasks, not n*k trials."""
    tasks = _tasks(12)
    mut = Mutation(id="m_ni", kind="prompt", patch={"on": True}, scope="all")
    # 12 tasks x 5 trials, all ties -> with n=12 and margin=0.02, MUST abstain
    gate = Gate(
        run=lambda _t, _cfg: 0.5,
        dev=tasks,
        trials=5,
        mode="non_inferior",
        margin=0.02,
    )
    d = gate.admit({}, mut)
    assert d.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d.detail["region_n"] == 12
    assert d.detail["needed"]["have"] == 12
    assert d.detail["needed"]["need"] > 0


# ---------------------------------------------------------------------------
# 2. Task-based power hints & 3. Informational pass@k / pass^k
# ---------------------------------------------------------------------------


def test_pass_at_k_and_pass_power_k_exact_and_eligibility():
    # Single task with n=4 trials, c=2 passes:
    # pass@2 = 1 - C(2,2)/C(4,2) = 1 - 1/6 = 5/6
    # pass^2 = C(2,2)/C(4,2) = 1/6
    p_at_2, elig_a = pass_at_k([[1.0, 0.0, 1.0, 0.0]], k=2)
    p_pow_2, elig_p = pass_power_k([[1.0, 0.0, 1.0, 0.0]], k=2)
    assert elig_a == 1 and elig_p == 1
    assert p_at_2 == pytest.approx(5.0 / 6.0)
    assert p_pow_2 == pytest.approx(1.0 / 6.0)

    # Fewer than k trials -> omitted (None, 0)
    assert pass_at_k([[1.0, 0.0]], k=3) == (None, 0)
    assert pass_power_k([[1.0, 0.0]], k=3) == (None, 0)

    # Continuous non-binary scores -> omitted (None, 0)
    assert pass_at_k([[0.5, 0.7, 0.9]], k=2) == (None, 0)
    assert pass_power_k([[0.5, 0.7, 0.9]], k=2) == (None, 0)


def test_pass_at_k_never_drives_verdict():
    """Higher pass@k with zero mean paired diff must still ABSTAIN."""
    # Base: half tasks [1,1,1], half [0,0,0] -> mean=0.5, pass@3=0.5, pass^3=0.5
    # Cand: every task [1,0,0] or [1,1,0] averaging 0.5 -> mean=0.5, pass@3=1.0!
    base = {
        f"t{i}": {"trials": [1, 1, 1] if i < 6 else [0, 0, 0]}
        for i in range(12)
    }
    cand = {
        f"t{i}": {"trials": [1, 1, 0] if i < 6 else [1, 0, 0]}
        for i in range(12)
    }
    d = compare_runs(base, cand)
    assert d.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d.detail["diff"] == pytest.approx(0.0)
    tr = d.detail["trials"]
    assert tr["pass_at_k"]["k"] == 3
    assert tr["pass_at_k"]["cand"] == pytest.approx(1.0)
    assert tr["pass_at_k"]["base"] == pytest.approx(0.5)
    # Report formatting includes pass@k and pass^k cleanly
    md = format_markdown([d])
    assert "pass@3" in md and "pass^3" in md
    payload = json.loads(format_json([d]))
    assert payload["decisions"][0]["detail"]["trials"]["pass_at_k"]["cand"] == pytest.approx(1.0)


def test_power_hint_counts_tasks_not_trials():
    """Abstain `need` hint counts tasks, not trials."""
    base = {f"t{i}": {"trials": [0, 0, 0]} for i in range(10)}
    # Small positive lift (+1/3 on 3 tasks, 0 on 7 tasks) -> abstains with need > 0
    cand = {
        f"t{i}": {"trials": [1, 0, 0] if i < 3 else [0, 0, 0]}
        for i in range(10)
    }
    d3 = compare_runs(base, cand)
    assert d3.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d3.detail["region_n"] == 10
    assert d3.detail["needed"]["have"] == 10
    assert d3.detail["needed"]["need"] >= 1

    # Double the trials per task with identical per-task means -> same task-based need
    base6 = {f"t{i}": {"trials": [0] * 6} for i in range(10)}
    cand6 = {
        f"t{i}": {"trials": [1, 1, 0, 0, 0, 0] if i < 3 else [0] * 6}
        for i in range(10)
    }
    d6 = compare_runs(base6, cand6)
    assert d6.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d6.detail["region_n"] == 10
    assert d6.detail["needed"]["have"] == 10
    assert d6.detail["needed"]["need"] == d3.detail["needed"]["need"]


# ---------------------------------------------------------------------------
# 4. Multi-trial adapters: jsonl, inspect epochs, harbor multi-trial dir
# ---------------------------------------------------------------------------


def test_jsonl_trials_adapter_preserves_trials(tmp_path: Path):
    base_p = _write_jsonl(
        tmp_path / "base.jsonl",
        [{"id": f"t{i}", "trials": [0, 0, 0]} for i in range(10)],
    )
    cand_p = _write_jsonl(
        tmp_path / "cand.jsonl",
        [{"id": f"t{i}", "trials": [1, 1, 0]} for i in range(10)],
    )
    loaded = load_eval_run(cand_p, fmt="jsonl")
    assert loaded["t0"].trials == (1.0, 1.0, 0.0)
    assert loaded["t0"].score == pytest.approx(2.0 / 3.0)

    d = compare_runs(base_p, cand_p)
    assert d.verdict == Verdict.COMMIT
    assert d.detail["region_n"] == 10
    assert d.detail["trials"]["min_trials"] == 3
    assert d.detail["trials"]["total_trials"] == 30


def test_inspect_epochs_adapter_preserves_trials(tmp_path: Path):
    def _make_eval_zip(path: Path, scores_by_epoch: list[float]) -> Path:
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("header.json", json.dumps({"status": "success"}))
            for i in range(10):
                for ep, sc in enumerate(scores_by_epoch, 1):
                    zf.writestr(
                        f"samples/t{i}_epoch_{ep}.json",
                        json.dumps({
                            "id": f"t{i}",
                            "epoch": ep,
                            "scores": {"match": {"value": "C" if sc else "I"}},
                        }),
                    )
        return path

    base_z = _make_eval_zip(tmp_path / "base.eval", [0.0, 0.0, 0.0])
    cand_z = _make_eval_zip(tmp_path / "cand.eval", [1.0, 1.0, 0.0])
    loaded = load_eval_run(cand_z, fmt="inspect")
    assert loaded["t0"].trials == (1.0, 1.0, 0.0)
    d = compare_runs(base_z, cand_z)
    assert d.verdict == Verdict.COMMIT
    assert d.detail["region_n"] == 10
    assert d.detail["trials"]["min_trials"] == 3


def test_harbor_multi_trial_dir_preserves_trials(tmp_path: Path):
    def _make_harbor_job(root: Path, rewards: list[float]) -> Path:
        root.mkdir()
        for i in range(10):
            for tr, rw in enumerate(rewards):
                tdir = root / f"task_{i}__trial{tr}" / "verifier"
                tdir.mkdir(parents=True)
                (tdir / "reward.txt").write_text(f"{rw}\n", encoding="utf-8")
        return root

    base_d = _make_harbor_job(tmp_path / "base_job", [0.0, 0.0, 0.0])
    cand_d = _make_harbor_job(tmp_path / "cand_job", [1.0, 1.0, 0.0])
    loaded = load_eval_run(cand_d, fmt="harbor")
    assert loaded["task_0"].trials == (1.0, 1.0, 0.0)
    d = compare_runs(base_d, cand_d)
    assert d.verdict == Verdict.COMMIT
    assert d.detail["region_n"] == 10
    assert d.detail["trials"]["min_trials"] == 3


# ---------------------------------------------------------------------------
# 5. Live --trials k (single-threaded & parallel determinism)
# ---------------------------------------------------------------------------


def test_live_trials_and_parallel_determinism(tmp_path: Path):
    tasks = _tasks(10)
    mut = Mutation(id="m_live", kind="prompt", patch={"on": True}, scope="all")
    calls = 0

    def agent(task: Task, cfg: dict) -> float:
        nonlocal calls
        calls += 1
        return 1.0 if cfg.get("on") else 0.0

    g1 = Gate(run=agent, dev=tasks, trials=3, workers=1, seed=7)
    d1 = g1.admit({}, mut)
    assert d1.verdict == Verdict.COMMIT
    assert d1.detail["region_n"] == 10
    assert d1.detail["trials"]["total_trials"] == 30
    assert calls == 10 * 3 * 2  # 10 tasks x 3 trials x 2 arms

    g4 = Gate(run=lambda _t, cfg: 1.0 if cfg.get("on") else 0.0, dev=tasks, trials=3, workers=4, seed=7)
    d4 = g4.admit({}, mut)
    assert d4.verdict == d1.verdict
    assert d4.detail["diff"] == d1.detail["diff"]
    assert d4.detail["p"] == d1.detail["p"]
    assert d4.detail["trials"] == d1.detail["trials"]


# ---------------------------------------------------------------------------
# 6. --budget-usd pre-call stop, cache flush, zero alpha, resume without repay
# ---------------------------------------------------------------------------


def test_budget_usd_stops_pre_call_flushes_cache_spends_no_alpha_and_resumes(tmp_path: Path):
    tasks = _tasks(10)
    mut = Mutation(id="m_budget", kind="prompt", patch={"on": True}, scope="all")
    cache_path = tmp_path / "cache.json"
    ledger_path = tmp_path / "ledger.jsonl"

    calls_run1 = 0

    def metered_agent(task: Task, cfg: dict) -> dict:
        nonlocal calls_run1
        calls_run1 += 1
        return {"score": 1.0 if cfg.get("on") else 0.0, "cost_usd": 0.10}

    # Budget $0.50 allows 5 fresh calls ($0.50 spent), then 6th call is blocked BEFORE calling run()
    g1 = Gate(
        run=metered_agent,
        dev=tasks,
        draws=1,
        cache_path=str(cache_path),
        ledger_path=str(ledger_path),
        budget_usd=0.50,
        max_call_cost_usd=0.10,
        name="metered",
    )
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g1.admit({}, mut)

    assert calls_run1 == 5
    # Cache MUST be flushed to disk with the 5 completed episodes
    assert cache_path.is_file()
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(cached["episodes"]) == 5
    # Zero alpha spent / zero ledger entries on budget stop
    assert not ledger_path.exists() or ledger_path.read_text(encoding="utf-8").strip() == ""

    # Resume with same cache and higher budget: only the remaining 15 calls run (not 20!)
    calls_run2 = 0

    def metered_agent_resume(task: Task, cfg: dict) -> dict:
        nonlocal calls_run2
        calls_run2 += 1
        return {"score": 1.0 if cfg.get("on") else 0.0, "cost_usd": 0.10}

    g2 = Gate(
        run=metered_agent_resume,
        dev=tasks,
        draws=1,
        cache_path=str(cache_path),
        ledger_path=str(ledger_path),
        budget_usd=5.00,
        max_call_cost_usd=0.10,
        name="metered",
    )
    d2 = g2.admit({}, mut)
    assert d2.verdict == Verdict.COMMIT
    assert calls_run2 == 15  # 20 total - 5 resumed from cache = 15


def test_budget_usd_cli_exits_4_and_invalid_exits_2(tmp_path: Path):
    tasks_p = _write_jsonl(
        tmp_path / "tasks.jsonl",
        [{"id": f"t{i}", "prompt": f"p{i}", "tags": {"k": "a"}} for i in range(8)],
    )
    cfg_p = tmp_path / "cfg.json"
    cfg_p.write_text("{}", encoding="utf-8")
    mut_p = tmp_path / "mut.json"
    mut_p.write_text(
        json.dumps({"id": "m1", "kind": "prompt", "patch": {"on": True}, "scope": "all"}),
        encoding="utf-8",
    )
    agent_p = tmp_path / "agent.py"
    agent_p.write_text(
        "def run(task, cfg):\n"
        "    return {'score': 1.0 if cfg.get('on') else 0.0, 'cost_usd': 0.25}\n",
        encoding="utf-8",
    )
    cache_p = tmp_path / "cache.json"

    # Negative budget -> InputError -> exit 2
    rc_bad = cli_main([
        "admit", str(mut_p),
        "--config", str(cfg_p),
        "--tasks", str(tasks_p),
        "--run", f"{agent_p}:run",
        "--budget-usd", "-1",
    ])
    assert rc_bad == 2

    # Valid tight budget -> AgentError -> exit 4 + cache flushed
    rc_stop = cli_main([
        "admit", str(mut_p),
        "--config", str(cfg_p),
        "--tasks", str(tasks_p),
        "--run", f"{agent_p}:run",
        "--draws", "1",
        "--cache", str(cache_p),
        "--budget-usd", "0.50",
        "--max-call-cost-usd", "0.25",
    ])
    assert rc_stop == 4
    assert cache_p.is_file()
    assert len(json.loads(cache_p.read_text(encoding="utf-8"))["episodes"]) == 2

    # Resume with --trials 2 and sufficient budget -> exit 0
    rc_ok = cli_main([
        "admit", str(mut_p),
        "--config", str(cfg_p),
        "--tasks", str(tasks_p),
        "--run", f"{agent_p}:run",
        "--trials", "2",
        "--cache", str(cache_p),
        "--budget-usd", "10.0",
        "--max-call-cost-usd", "0.25",
        "--json",
    ])
    assert rc_ok == 0


def test_budget_usd_invalid_type_raises_input_error():
    with pytest.raises(InputError):
        Gate(run=lambda _t, _c: 1.0, dev=_tasks(8), budget_usd=float("nan"))
    with pytest.raises(InputError):
        Gate(run=lambda _t, _c: 1.0, dev=_tasks(8), budget_usd=-0.01)
    with pytest.raises(InputError):
        Gate(run=lambda _t, _c: 1.0, dev=_tasks(8), trials=0)
