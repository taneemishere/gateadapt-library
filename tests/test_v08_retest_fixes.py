"""Regression tests for all v0.8 retest findings."""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from gateadapt import (
    Gate,
    Mutation,
    Task,
    Verdict,
    compare_runs,
    exact_match,
    live_run,
    llm_generate,
    llm_judge,
    load_eval_run,
    merge_fragments,
)
from gateadapt.cli import main as cli_main
from gateadapt.errors import AgentError, InputError
from gateadapt.llm import ChatClient
from gateadapt.stats import summarize_trials


def _tasks(n: int) -> list[Task]:
    return [Task(id=f"t{i}", tags={"kind": "qa"}, data={"question": f"q{i}", "gold": "4"}) for i in range(n)]


def _fake_opener(content: str = "4", prompt_tokens: int = 100, completion_tokens: int = 50):
    calls: list[dict] = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=300):
        calls.append(json.loads(req.data.decode("utf-8")))
        body = json.dumps({
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        }).encode("utf-8")
        return _Resp(body)

    return opener, calls


# ---------------------------------------------------------------------------
# 1. Hard live --budget-usd limit
# ---------------------------------------------------------------------------


def test_budget_usd_zero_cap_blocks_before_first_call():
    calls = 0

    def metered(_t, _c):
        nonlocal calls
        calls += 1
        return {"score": 1.0, "cost_usd": 0.01}

    g = Gate(run=metered, dev=_tasks(8), draws=1, budget_usd=0.0)
    mut = Mutation(id="m_zero", patch={"on": True}, scope="all")
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g.admit({}, mut)
    assert calls == 0


def test_budget_usd_over_cap_single_call_blocked_pre_dispatch_and_unbounded_rejected(tmp_path: Path):
    cache_p = tmp_path / "cache.json"
    calls = 0

    def metered(_t, _c):
        nonlocal calls
        calls += 1
        return {"score": 1.0, "cost_usd": 0.01}

    # Custom runner with positive budget_usd but no max_call_cost_usd -> InputError before any call
    with pytest.raises(InputError, match="max-call-cost-usd"):
        Gate(run=metered, dev=_tasks(8), draws=1, budget_usd=0.005)
    assert calls == 0

    # With max_call_cost_usd=0.01 against budget_usd=0.005 -> blocked PRE-DISPATCH (0 calls!)
    g = Gate(
        run=metered,
        dev=_tasks(8),
        draws=1,
        cache_path=str(cache_p),
        budget_usd=0.005,
        max_call_cost_usd=0.01,
        name="overcap",
    )
    mut = Mutation(id="m_over", patch={"on": True}, scope="all")
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g.admit({}, mut)
    assert calls == 0


def test_budget_usd_parallel_workers_never_overshoot(tmp_path: Path):
    cache_p = tmp_path / "cache.json"
    calls = 0

    def metered(_t, cfg):
        nonlocal calls
        calls += 1
        return {"score": 1.0 if cfg.get("on") else 0.0, "cost_usd": 0.01}

    g = Gate(
        run=metered,
        dev=_tasks(8),
        draws=1,
        workers=4,
        cache_path=str(cache_p),
        budget_usd=0.01,
        max_call_cost_usd=0.01,
        name="par_cap",
    )
    mut = Mutation(id="m_par", patch={"on": True}, scope="all")
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g.admit({}, mut)
    # Only 1 worker can reserve $0.01; the other 3 stop BEFORE calling run()
    assert calls == 1
    assert g.surface.spent_usd == pytest.approx(0.01)


def test_budget_usd_fails_closed_on_unpriced_live_run():
    opener, http_calls = _fake_opener("4")
    llm = ChatClient(api_key="k", model="m", url="http://stub", opener=opener, max_rpm=6000)
    run = live_run(llm, exact_match())
    g = Gate(run=run, dev=_tasks(8), draws=1, budget_usd=0.05)
    mut = Mutation(id="m_unpriced", patch={"system_prompt": "hi"}, scope="all")
    with pytest.raises(AgentError, match="no pricing configured"):
        g.admit({}, mut)
    # Fail-closed BEFORE making even 1 HTTP call
    assert len(http_calls) == 0


def test_budget_usd_priced_live_run_unaffordable_and_judge_and_synthesis():
    # Individually unaffordable cost_per_call_usd=$0.02 against $0.01 cap -> 0 HTTP calls
    opener1, calls1 = _fake_opener("4")
    llm1 = ChatClient(
        api_key="k",
        model="m",
        url="http://stub",
        opener=opener1,
        max_rpm=6000,
        cost_per_call_usd=0.02,
    )
    g1 = Gate(run=live_run(llm1, exact_match()), dev=_tasks(8), draws=1, budget_usd=0.01)
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g1.admit({}, Mutation(id="m_unaff", patch={"system_prompt": "hi"}, scope="all"))
    assert len(calls1) == 0

    # Priced live_run + llm_judge: each episode makes 2 requests ($0.01 each = $0.02/episode)
    # Cap $0.03 allows 3 HTTP calls max (episode 1 = 2 calls, episode 2 model call = 3rd call, judge blocked!)
    opener2, calls2 = _fake_opener("CORRECT")
    llm2 = ChatClient(
        api_key="k",
        model="m",
        url="http://stub",
        opener=opener2,
        max_rpm=6000,
        cost_per_call_usd=0.01,
    )
    g2 = Gate(
        run=live_run(llm2, llm_judge(llm2)),
        dev=_tasks(8),
        draws=1,
        budget_usd=0.03,
    )
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g2.admit({}, Mutation(id="m_judge", patch={"system_prompt": "hi"}, scope="all"))
    assert len(calls2) == 3
    assert g2.surface.spent_usd == pytest.approx(0.03)

    # llm_generate synthesis call respects active budget cap
    opener3, calls3 = _fake_opener('[{"id": "s1", "tags": {}, "question": "q", "gold": "4"}]')
    llm3 = ChatClient(
        api_key="k",
        model="m",
        url="http://stub",
        opener=opener3,
        max_rpm=6000,
        cost_per_call_usd=0.02,
    )
    g3 = Gate(
        run=lambda _t, _c: {"score": 0.5, "cost_usd": 0.001},
        dev=_tasks(8),
        generate=llm_generate(llm3, "qa"),
        draws=1,
        budget_usd=0.017,  # 16 dev calls = $0.016, synthesis needs $0.02 -> blocked before HTTP!
        max_call_cost_usd=0.001,
    )
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g3.admit({}, Mutation(id="m_syn", patch={"on": True}, scope="all"))
    assert len(calls3) == 0


def test_token_priced_preflight_missing_usage_retry_validation_and_no_budget_telemetry(tmp_path: Path):
    import urllib.error

    # 1. Invalid pricing rates rejected at ChatClient construction before any request
    with pytest.raises(InputError):
        ChatClient(api_key="k", model="m", url="http://stub", cost_per_call_usd=float("nan"))
    with pytest.raises(InputError):
        ChatClient(api_key="k", model="m", url="http://stub", input_cost_per_1m=-1.0)
    with pytest.raises(InputError):
        ChatClient(api_key="k", model="m", url="http://stub", output_cost_per_1m=float("inf"))

    # 2. Token pricing WITHOUT max_tokens refused pre-dispatch under budget_usd (0 calls)
    opener_nomax, calls_nomax = _fake_opener("4", prompt_tokens=10, completion_tokens=2000)
    llm_nomax = ChatClient(
        api_key="k", model="m", url="http://stub", opener=opener_nomax, max_rpm=6000,
        output_cost_per_1m=10.0,
    )
    g_nomax = Gate(run=live_run(llm_nomax, exact_match()), dev=_tasks(8), draws=1, budget_usd=0.015)
    with pytest.raises(AgentError, match="explicit max_tokens"):
        g_nomax.admit({}, Mutation(id="m_nomax", patch={"system_prompt": "hi"}, scope="all"))
    assert len(calls_nomax) == 0

    # 3. Token pricing WITH max_tokens=2000 at $10/1M ($0.020 ceiling) blocked pre-dispatch under $0.015 cap
    llm_max = ChatClient(
        api_key="k", model="m", url="http://stub", opener=opener_nomax, max_rpm=6000,
        max_tokens=2000, output_cost_per_1m=10.0,
    )
    g_max = Gate(run=live_run(llm_max, exact_match()), dev=_tasks(8), draws=1, budget_usd=0.015)
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g_max.admit({}, Mutation(id="m_max", patch={"system_prompt": "hi"}, scope="all"))
    assert len(calls_nomax) == 0

    # 4. Missing usage object retains conservative reservation (never settles at $0)
    no_usage_calls = 0

    class _NoUsageResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener_no_usage(req, timeout=300):
        nonlocal no_usage_calls
        no_usage_calls += 1
        return _NoUsageResp(json.dumps({"choices": [{"message": {"content": "4"}}]}).encode("utf-8"))

    llm_nu = ChatClient(
        api_key="k", model="m", url="http://stub", opener=opener_no_usage, max_rpm=6000,
        max_tokens=1000, output_cost_per_1m=10.0,  # $0.01 ceiling per request
    )
    g_nu = Gate(run=live_run(llm_nu, exact_match()), dev=_tasks(8), draws=1, budget_usd=0.015)
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g_nu.admit({}, Mutation(id="m_nu", patch={"system_prompt": "hi"}, scope="all"))
    assert no_usage_calls == 1
    assert g_nu.surface.spent_usd == pytest.approx(0.01)

    # 5. Post-dispatch failure retains reservation so retry cannot double-spend a $0.01 cap
    fail_calls = 0

    def opener_fail(req, timeout=300):
        nonlocal fail_calls
        fail_calls += 1
        raise urllib.error.URLError("connection reset after send")

    llm_fail = ChatClient(
        api_key="k", model="m", url="http://stub", opener=opener_fail, max_rpm=6000,
        retries=3, cost_per_call_usd=0.01,
    )
    g_fail = Gate(run=live_run(llm_fail, exact_match()), dev=_tasks(8), draws=1, budget_usd=0.01)
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g_fail.admit({}, Mutation(id="m_fail", patch={"system_prompt": "hi"}, scope="all"))
    assert fail_calls == 1
    assert g_fail.surface.spent_usd == pytest.approx(0.01)

    # 6. Token-priced telemetry reports actual cost ($0.002) even with NO budget_usd
    cache_p = tmp_path / "tok_cache.json"
    opener_tok, _ = _fake_opener("4", prompt_tokens=100, completion_tokens=100)
    llm_tok = ChatClient(
        api_key="k", model="m", url="http://stub", opener=opener_tok, max_rpm=6000,
        input_cost_per_1m=10.0, output_cost_per_1m=10.0,
    )
    run_tok = live_run(llm_tok, exact_match())
    res = run_tok(_tasks(1)[0], {})
    assert isinstance(res, dict)
    assert res["cost_usd"] == pytest.approx(0.002)
    g_tok = Gate(run=run_tok, dev=_tasks(8), draws=1, cache_path=str(cache_p))
    g_tok.admit({}, Mutation(id="m_tok", patch={"system_prompt": "hi"}, scope="all"))
    meta_entries = json.loads(cache_p.read_text(encoding="utf-8"))["meta"]
    first_meta = next(iter(meta_entries.values()))[0]
    assert first_meta["cost_usd"] == pytest.approx(0.002)

    # 7. Overridden model without model_pricing refused pre-dispatch under budget_usd
    opener_ov, calls_ov = _fake_opener("4", prompt_tokens=10, completion_tokens=10)
    llm_ov = ChatClient(
        api_key="k", model="cheap-model", url="http://stub", opener=opener_ov, max_rpm=6000,
        max_tokens=100, input_cost_per_1m=1.0, output_cost_per_1m=1.0,
    )
    g_ov = Gate(run=live_run(llm_ov, exact_match()), dev=_tasks(8), draws=1, budget_usd=1.0)
    with pytest.raises(AgentError, match="overridden model"):
        g_ov.admit({}, Mutation(id="m_ov", patch={"model": "expensive-model"}, scope="all"))
    assert len(calls_ov) == 1  # baseline ran on cheap-model; candidate blocked BEFORE HTTP on expensive-model


def test_custom_generate_bound_forwarded_fields_and_retry_telemetry_parity(tmp_path: Path, monkeypatch):
    import urllib.error

    import gateadapt.llm as llm_mod

    monkeypatch.setattr(llm_mod.time, "sleep", lambda _s: None)

    # 1. Custom generate() without max_generate_cost_usd rejected at Gate init (0 calls)
    gen_calls = 0

    def custom_gen(_region, _n, _rng):
        nonlocal gen_calls
        gen_calls += 1
        return [Task(id="syn_1", tags={}, data={"question": "q", "gold": "4"})]

    with pytest.raises(InputError, match="max_generate_cost_usd"):
        Gate(
            run=lambda _t, _c: {"score": 0.5, "cost_usd": 0.001},
            dev=_tasks(8),
            generate=custom_gen,
            draws=1,
            budget_usd=0.017,
            max_call_cost_usd=0.001,
        )
    assert gen_calls == 0

    # With max_generate_cost_usd=0.005 and only $0.001 left after 16 dev calls -> blocked pre-dispatch (0 calls)
    g_gen = Gate(
        run=lambda _t, _c: {"score": 0.5, "cost_usd": 0.001},
        dev=_tasks(8),
        generate=custom_gen,
        draws=1,
        budget_usd=0.017,
        max_call_cost_usd=0.001,
        max_generate_cost_usd=0.005,
    )
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g_gen.admit({}, Mutation(id="m_gen_cap", patch={"on": True}, scope="all"))
    assert gen_calls == 0

    # 2. Forwarded message fields (e.g. 'name') are included in preflight input bound
    fwd_calls = 0

    class _TokResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener_fwd(req, timeout=300):
        nonlocal fwd_calls
        fwd_calls += 1
        body = json.loads(req.data.decode("utf-8"))
        # Provider bills both content and forwarded 'name'
        pt = sum(len(str(m.get("content", ""))) + len(str(m.get("name", ""))) for m in body["messages"])
        return _TokResp(
            json.dumps({
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": pt, "completion_tokens": 1},
            }).encode("utf-8")
        )

    from gateadapt.surface import BudgetTracker

    llm_fwd = ChatClient(
        api_key="k", model="m", url="http://stub", opener=opener_fwd, max_rpm=6000,
        max_tokens=1, input_cost_per_1m=1000.0, output_cost_per_1m=1000.0,
    )
    tracker_fwd = BudgetTracker(0.001)
    with tracker_fwd.activate(), pytest.raises(AgentError, match="budget cap exceeded"):
        llm_fwd.chat([{"role": "user", "name": "x" * 2000, "content": "hi"}])
    assert fwd_calls == 0

    # 3. Successful retry telemetry parity: capped includes retained failure cost ($0.020 == tracker $0.020)
    attempt_n = 0

    def opener_flaky(req, timeout=300):
        nonlocal attempt_n
        attempt_n += 1
        if attempt_n == 1:
            raise urllib.error.URLError("lost first response")
        return _TokResp(
            json.dumps({
                "choices": [{"message": {"content": "4"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            }).encode("utf-8")
        )

    cache_retry = tmp_path / "retry_cache.json"
    llm_retry = ChatClient(
        api_key="k", model="m", url="http://stub", opener=opener_flaky, max_rpm=6000,
        retries=3, cost_per_call_usd=0.01,
    )
    g_retry = Gate(
        run=live_run(llm_retry, exact_match()),
        dev=_tasks(1),
        draws=1,
        cache_path=str(cache_retry),
        budget_usd=0.025,
    )
    # Run 1 episode (baseline on t0): attempt 1 fails ($0.01 retained) + attempt 2 succeeds ($0.01) = $0.02
    g_retry.surface.draw(_tasks(1)[0], {}, 0)
    g_retry.surface.flush()
    assert g_retry.surface.spent_usd == pytest.approx(0.02)
    meta_retry = next(iter(json.loads(cache_retry.read_text(encoding="utf-8"))["meta"].values()))[0]
    assert meta_retry["cost_usd"] == pytest.approx(0.02)

    # 4. Uncapped retry omits cost_usd (unknown) rather than silently reporting only the final attempt
    attempt_n = 0
    res_uncapped = live_run(llm_retry, exact_match())(_tasks(1)[0], {})
    assert isinstance(res_uncapped, dict)
    assert "cost_usd" not in res_uncapped

    # 5. llm_generate with an opaque duck-typed client does NOT get provider-budgeted exemption
    opaque_calls = 0

    class _OpaqueClient:
        def chat(self, _messages, **_kw):
            nonlocal opaque_calls
            opaque_calls += 1
            return "[]"

    gen_opaque = llm_generate(_OpaqueClient(), "qa")
    # Without max_generate_cost_usd -> InputError at Gate init
    with pytest.raises(InputError, match="max_generate_cost_usd"):
        Gate(
            run=lambda _t, _c: {"score": 0.5, "cost_usd": 0.001},
            dev=_tasks(8),
            generate=gen_opaque,
            draws=1,
            budget_usd=0.017,
            max_call_cost_usd=0.001,
        )
    # With max_generate_cost_usd=0.010 and only $0.001 left -> blocked pre-dispatch (0 calls!)
    g_opaque = Gate(
        run=lambda _t, _c: {"score": 0.5, "cost_usd": 0.001},
        dev=_tasks(8),
        generate=gen_opaque,
        draws=1,
        budget_usd=0.017,
        max_call_cost_usd=0.001,
        max_generate_cost_usd=0.010,
    )
    with pytest.raises(AgentError, match="budget cap exceeded"):
        g_opaque.admit({}, Mutation(id="m_opaque_gen", patch={"on": True}, scope="all"))
    assert opaque_calls == 0

    # 6. CLI admit accepts --generate + --budget-usd + --max-call-cost-usd + --max-generate-cost-usd
    agent_py = tmp_path / "gen_agent.py"
    agent_py.write_text(
        "from gateadapt.models import Task\n"
        "def run(t, c):\n"
        "    return {'score': 0.5, 'cost_usd': 0.001}\n"
        "def generate(region, n, rng):\n"
        "    return [Task(id=f'syn_{i}', tags={}, data={'question': 'q', 'gold': '4'}) for i in range(n)]\n",
        encoding="utf-8",
    )
    tasks_p = tmp_path / "dev.jsonl"
    tasks_p.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "tags": {}, "data": {"question": "q", "gold": "4"}}) for i in range(8)) + "\n",
        encoding="utf-8",
    )
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text("enabled: false\n", encoding="utf-8")
    mut_p = tmp_path / "mut.yaml"
    mut_p.write_text("id: m_cli_gen\npatch:\n  enabled: true\nscope: all\n", encoding="utf-8")

    # Blocked pre-dispatch when --max-generate-cost-usd exceeds remaining budget -> exit 4
    rc_gen_stop = cli_main([
        "admit", str(mut_p),
        "--config", str(cfg_p),
        "--tasks", str(tasks_p),
        "--run", f"{agent_py}:run",
        "--generate", f"{agent_py}:generate",
        "--draws", "1",
        "--budget-usd", "0.017",
        "--max-call-cost-usd", "0.001",
        "--max-generate-cost-usd", "0.010",
    ])
    assert rc_gen_stop == 4

    # 7. Priced duck-typed live_run client never fabricates $0.00 or bypasses a 1-call budget
    duck_calls = 0

    class _PricedDuckClient:
        has_pricing = True

        def chat(self, _messages, **_kw):
            nonlocal duck_calls
            duck_calls += 1
            return "4"

    g_duck = Gate(
        run=live_run(_PricedDuckClient(), exact_match()),
        dev=_tasks(2),
        draws=1,
        budget_usd=0.010,
        max_call_cost_usd=0.010,
    )
    with pytest.raises(AgentError, match="ChatClient"):
        g_duck.admit({}, Mutation(id="m_duck", patch={"system_prompt": "hi"}, scope="all"))
    assert duck_calls == 0

    # Without a budget, priced duck client returns plain float (never fabricates cost_usd=0.0)
    duck_res = live_run(_PricedDuckClient(), exact_match())(_tasks(1)[0], {})
    assert isinstance(duck_res, float)


def test_readme_fragment_lifecycle_preserves_original_merge_order_on_refresh(tmp_path: Path):
    import os
    import shutil
    import subprocess

    from gateadapt.ledger import merge_fragments

    def git(*args: str) -> str:
        r = subprocess.run(
            ["git", *args], cwd=tmp_path, encoding="utf-8", capture_output=True, check=True
        )
        return r.stdout

    git("init", "-b", "main")
    git("config", "user.name", "dev")
    git("config", "user.email", "dev@example.com")
    (tmp_path / "eval" / "ledger.d").mkdir(parents=True)
    ledger_p = tmp_path / "eval" / "ledger.jsonl"
    ledger_p.write_text("", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "init")

    # Two PRs in the same family with alpha=0.05 (wealth=0.05 -> only first PR fits 0.03)
    def make_frag(pr: int, mid: str) -> str:
        return json.dumps({
            "schema_version": 1,
            "pr_number": pr,
            "mutation_id": mid,
            "family": "fam",
            "wealth": 0.05,
            "fragment_key": f"pr-{pr}:{mid}",
            "events": [
                {"event": "look_spend", "family": "fam", "alpha": 0.03, "mutation_id": mid},
                {"event": "decision", "mutation_id": mid, "verdict": "commit", "family": "fam"},
            ],
        })

    f102 = tmp_path / "eval" / "ledger.d" / "pr-102-m2-22222222.json"
    f101 = tmp_path / "eval" / "ledger.d" / "pr-101-m1-11111111.json"

    # Merge PR #102 first, then PR #101
    f102.write_text(make_frag(102, "m2"), encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "merge PR #102")
    f101.write_text(make_frag(101, "m1"), encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "merge PR #101")

    # Whitespace-only refresh of #102 MUST NOT move #102 behind #101
    f102.write_text(make_frag(102, "m2") + "\n   \n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "whitespace refresh PR #102")

    collect_cmd = (
        "git log --reverse --first-parent --no-renames --name-status --diff-filter=AD --pretty=format: HEAD -- 'eval/ledger.d/*.json'"
        " | awk -F '\\t' '"
        '$1 == "A" && NF >= 2 { if (!active[$2]) { active[$2] = ++seq; path[seq] = $2 } }'
        ' $1 == "D" && NF >= 2 { if (active[$2]) { delete path[active[$2]]; delete active[$2] } }'
        " END { for (i = 1; i <= seq; i++) if (i in path) print path[i] }'"
        ' | while IFS= read -r f; do [ -f "$f" ] && printf "%s\\n" "$f"; done'
    )

    def collect_ordered() -> list[str]:
        raw = git(
            "log", "--reverse", "--first-parent", "--no-renames",
            "--name-status", "--diff-filter=AD", "--pretty=format:",
            "HEAD", "--", "eval/ledger.d/*.json",
        )
        active: dict[str, int] = {}
        order: dict[int, str] = {}
        seq = 0
        for line in raw.splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            status, p = parts[0], parts[1]
            if status == "A" and p not in active:
                seq += 1
                active[p] = seq
                order[seq] = p
            elif status == "D" and p in active:
                order.pop(active.pop(p), None)
        py_res = [order[i] for i in sorted(order) if (tmp_path / order[i]).is_file()]
        if os.name != "nt" and shutil.which("bash") and shutil.which("awk"):
            sh_res = subprocess.run(
                ["bash", "-c", collect_cmd],
                cwd=tmp_path,
                encoding="utf-8",
                capture_output=True,
                check=True,
            ).stdout.strip().splitlines()
            assert sh_res == py_res
        return py_res

    ordered = collect_ordered()
    assert ordered == [
        "eval/ledger.d/pr-102-m2-22222222.json",
        "eval/ledger.d/pr-101-m1-11111111.json",
    ]

    # Actual merge replay awards scarce family wealth (0.05) to #102, refusing #101
    res = merge_fragments(
        ledger_p, [tmp_path / p for p in ordered], wealth=0.05, delete_merged=False
    )
    assert [m["mutation_id"] for m in res["merged"]] == ["m2"]
    assert [r["mutation_id"] for r in res["refused"]] == ["m1"]

    # Explicit deletion + reintroduction of #102 moves it to the new introduction position (after #101)
    f102.unlink()
    git("add", "-A")
    git("commit", "-m", "delete PR #102")
    f102.write_text(make_frag(102, "m2"), encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "reintroduce PR #102")
    ordered_after = collect_ordered()
    assert ordered_after == [
        "eval/ledger.d/pr-101-m1-11111111.json",
        "eval/ledger.d/pr-102-m2-22222222.json",
    ]

    # Same-commit deletion of #102 + introduction of nearly identical #105 (Git R09x similarity)
    # is NOT dropped when --no-renames is passed, and replay accepts + deletes #105 cleanly
    f105 = tmp_path / "eval" / "ledger.d" / "pr-105-m5-55555555.json"
    f102.unlink()
    f105.write_text(make_frag(105, "m5").replace('"fam"', '"fam2"'), encoding="utf-8")
    git("add", "-A")
    git("commit", "-m", "replace #102 with similar #105 in one commit")
    ordered_rep = collect_ordered()
    assert ordered_rep == [
        "eval/ledger.d/pr-101-m1-11111111.json",
        "eval/ledger.d/pr-105-m5-55555555.json",
    ]
    res_rep = merge_fragments(
        ledger_p, [tmp_path / p for p in ordered_rep], wealth=0.05, delete_merged=True
    )
    assert [m["mutation_id"] for m in res_rep["merged"]] == ["m5"]
    assert [r["mutation_id"] for r in res_rep["refused"]] == ["m1"]
    assert not f105.exists()
    assert f101.exists()


# ---------------------------------------------------------------------------
# 2. Cross-PR ledger: require PR key on all fragments & read-only sequence balance
# ---------------------------------------------------------------------------


def test_explicit_write_fragment_requires_pr_number_and_merge_rejects_unkeyed(tmp_path: Path):
    base_p = tmp_path / "base.jsonl"
    cand_p = tmp_path / "cand.jsonl"
    base_p.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 0.0}) for i in range(8)) + "\n", encoding="utf-8")
    cand_p.write_text("\n".join(json.dumps({"id": f"t{i}", "score": 1.0}) for i in range(8)) + "\n", encoding="utf-8")

    # --write-fragment without --pr-number -> exit 2
    rc = cli_main([
        "compare", str(base_p), str(cand_p),
        "--write-fragment", str(tmp_path / "frag.json"),
    ])
    assert rc == 2

    # Unkeyed fragment JSON rejected by merge_fragments
    unkeyed = tmp_path / "unkeyed.json"
    unkeyed.write_text(
        json.dumps({"schema_version": 1, "mutation_id": "m1", "family": "f", "wealth": 0.1, "events": []}),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="pr_number"):
        merge_fragments(tmp_path / "ledger.jsonl", [unkeyed])


def test_read_only_sequence_preserves_accumulated_family_budget(tmp_path: Path):
    ledger_p = tmp_path / "ledger.jsonl"
    tasks = _tasks(10)
    # 5 wins -> ABSTAIN (keeps its 0.025 look spend in wealth=0.05)
    def agent(task: Task, cfg: dict) -> float:
        idx = int(task.id[1:])
        return 1.0 if (cfg.get("on") and idx < 5) else 0.0

    # Seed main ledger with 1 abstain (spends 0.025 of 0.05, leaving 0.025 = 1 look)
    g_seed = Gate(run=agent, dev=tasks, draws=1, alpha=0.05, wealth=0.05, ledger_path=str(ledger_p))
    d0 = g_seed.admit({}, Mutation(id="m0", patch={"on": True}, scope="all", family="fam"))
    assert d0.verdict == Verdict.ABSTAIN_WITH_RECORD
    before = ledger_p.read_bytes()

    # Reuse ONE read-only Gate for two same-family mutations:
    # m1 consumes the last 0.025 in memory; m2 MUST see family_budget_exhausted!
    g_ro = Gate(
        run=agent,
        dev=tasks,
        draws=1,
        alpha=0.05,
        wealth=0.05,
        ledger_path=str(ledger_p),
        ledger_read_only=True,
    )
    d1 = g_ro.admit({}, Mutation(id="m1", patch={"on": True}, scope="all", family="fam"))
    d2 = g_ro.admit({}, Mutation(id="m2", patch={"on": True}, scope="all", family="fam"))
    assert d1.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d1.detail.get("reason") != "family_budget_exhausted"
    assert d2.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d2.detail.get("reason") == "family_budget_exhausted"
    assert ledger_p.read_bytes() == before


# ---------------------------------------------------------------------------
# 3. Adapters (Promptfoo repeats, Harbor summary, JSONL --scorer arrays),
#    paired pass@k eligibility, unequal trial refusal, --pass-k
# ---------------------------------------------------------------------------


def test_promptfoo_repeats_harbor_summary_and_jsonl_scorer_trials(tmp_path: Path):
    # Promptfoo repeats for same promptIdx/provider preserve trials
    pf = tmp_path / "pf.json"
    pf.write_text(
        json.dumps({
            "results": {
                "results": [
                    {"testIdx": 0, "promptIdx": 0, "provider": "p1", "score": 1.0},
                    {"testIdx": 0, "promptIdx": 0, "provider": "p1", "score": 0.0},
                    {"testIdx": 0, "promptIdx": 0, "provider": "p1", "score": 1.0},
                ]
            }
        }),
        encoding="utf-8",
    )
    pf_loaded = load_eval_run(pf, fmt="promptfoo")
    assert pf_loaded["test-0"].trials == (1.0, 0.0, 1.0)
    assert pf_loaded["test-0"].score == pytest.approx(2.0 / 3.0)

    # Harbor job summary preserves trials
    hb = tmp_path / "result.json"
    hb.write_text(
        json.dumps({
            "stats": {
                "evals": {
                    "e1": {
                        "reward_stats": {
                            "reward": {
                                "1.0": ["task_a__trial1"],
                                "0.0": ["task_a__trial2"],
                            }
                        }
                    }
                }
            }
        }),
        encoding="utf-8",
    )
    hb_loaded = load_eval_run(hb, fmt="harbor")
    assert hb_loaded["task_a"].trials == (1.0, 0.0)
    assert hb_loaded["task_a"].score == pytest.approx(0.5)

    # JSONL --scorer with trial array
    jl = tmp_path / "scored.jsonl"
    jl.write_text(json.dumps({"id": "t0", "scores": {"acc": [0, 1, 1]}}) + "\n", encoding="utf-8")
    jl_loaded = load_eval_run(jl, fmt="jsonl", scorer="acc")
    assert jl_loaded["t0"].trials == (0.0, 1.0, 1.0)
    assert jl_loaded["t0"].score == pytest.approx(2.0 / 3.0)


def test_pass_k_paired_eligibility_unequal_refusal_and_explicit_pass_k():
    # Disjoint binary cases across arms -> NO pass_at_k / pass_power_k reported
    summary = summarize_trials(
        base_trials=[[1.0, 0.0], [0.5, 0.5]],
        cand_trials=[[0.5, 0.5], [1.0, 0.0]],
        k=2,
    )
    assert "pass_at_k" not in summary
    assert "pass_power_k" not in summary

    # Unequal trial counts on the same task -> InputError (no silent truncation)
    with pytest.raises(InputError, match="unequal trial counts"):
        compare_runs(
            {f"t{i}": {"trials": [0, 0, 0]} for i in range(8)},
            {f"t{i}": {"trials": [1, 1, 1, 1, 1]} for i in range(8)},
        )

    # One singleton task + 9 tasks with 3 trials: explicit pass_k=3 reports over 9 eligible tasks
    base = {"t0": {"trials": [0]}, **{f"t{i}": {"trials": [0, 0, 0]} for i in range(1, 10)}}
    cand = {"t0": {"trials": [1]}, **{f"t{i}": {"trials": [1, 1, 0]} for i in range(1, 10)}}
    d = compare_runs(base, cand, pass_k=3)
    assert d.detail["trials"]["pass_at_k"]["k"] == 3
    assert d.detail["trials"]["pass_at_k"]["eligible_tasks"] == 9
    assert d.detail["trials"]["pass_power_k"]["eligible_tasks"] == 9


# ---------------------------------------------------------------------------
# 4. Control-character mutation IDs & sequence JUnit final lifecycle state
# ---------------------------------------------------------------------------


def test_control_char_and_whitespace_mutation_ids_rejected():
    for bad in ("\x01", "\x1b\x7f", "\n\t", "   "):
        with pytest.raises(InputError, match="visible non-whitespace"):
            Mutation(id=bad, patch={"x": 1})
    # Valid visible Unicode IDs still work
    assert Mutation(id="fix-α", patch={"x": 1}).id == "fix-α"


def test_sequence_junit_reflects_final_conditional_promotion(tmp_path: Path):
    # A only helps when B is also active -> A defers, B commits & promotes A to CONDITIONAL
    tasks_p = tmp_path / "tasks.jsonl"
    tasks_p.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "tags": {"k": "a"}}) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    probe_p = tmp_path / "probe.jsonl"
    probe_p.write_text(
        "\n".join(json.dumps({"id": f"p{i}", "tags": {"k": "a"}}) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    cfg_p = tmp_path / "cfg.json"
    cfg_p.write_text("{}", encoding="utf-8")
    ma_p = tmp_path / "a.json"
    ma_p.write_text(json.dumps({"id": "mut_a", "kind": "prompt", "patch": {"a": True}, "scope": "all"}), encoding="utf-8")
    mb_p = tmp_path / "b.json"
    mb_p.write_text(json.dumps({"id": "mut_b", "kind": "prompt", "patch": {"b": True}, "scope": "all"}), encoding="utf-8")
    agent_p = tmp_path / "agent.py"
    agent_p.write_text(
        "def run(task, cfg):\n"
        "    if cfg.get('a') and cfg.get('b'):\n"
        "        return 1.0\n"
        "    if cfg.get('b'):\n"
        "        return 0.5\n"
        "    return 0.0\n",
        encoding="utf-8",
    )
    junit_p = tmp_path / "seq.xml"
    rc = cli_main([
        "sequence", str(ma_p), str(mb_p),
        "--config", str(cfg_p),
        "--tasks", str(tasks_p),
        "--probe", str(probe_p),
        "--run", f"{agent_p}:run",
        "--draws", "1",
        "--junit", str(junit_p),
    ])
    assert rc == 0
    root = ET.fromstring(junit_p.read_text(encoding="utf-8"))
    cases = {tc.attrib["name"]: tc for tc in root.findall(".//testcase")}
    # Both mut_a (promoted to CONDITIONAL) and mut_b (COMMITTED) MUST pass in JUnit (no <skipped>)
    assert cases["mut_a"].find("skipped") is None
    assert cases["mut_a"].find("failure") is None
    assert cases["mut_b"].find("skipped") is None
    assert cases["mut_b"].find("failure") is None
