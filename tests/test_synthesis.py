"""G2 direction-blind synthesis: shared family budget, cumulative test pool,
reserve deck / generator item sources, probe still gates the final commit."""

import random

from conftest import BASE_CFG, scripted_run

from gateadapt import Mutation, Task, Verdict
from gateadapt.gate import Gate


def answers(n, prefix, seed, fresh=False):
    """Tag-poor world: every task is an answer with no split-worthy fields,
    nothing for the heterogeneity scan to refine, so synthesis runs on the
    declared scope itself."""
    rng = random.Random(seed)
    tags = {"type": "answer"}
    if fresh:
        tags = dict(tags, fresh=True)
    return [
        Task(id=f"{prefix}-{i:03d}", tags=dict(tags), data={"p": round(rng.uniform(0.25, 0.75), 3)})
        for i in range(n)
    ]


def lift(eff):
    return scripted_run(topk_answer=(eff, lambda t: True))


def gate(dev, probe=None, reserve=None, generate=None, effect=0.20, **kw):
    return Gate(
        run=lift(effect),
        dev=dev,
        probe=probe,
        reserve=reserve,
        generate=generate,
        seed=1,
        items_per_round=24,
        **kw,
    )


def LIFT_MUT():
    return Mutation(id="tk", patch={"retrieval.top_k": 8}, scope="all")


class TestSynthesis:
    def test_commit_via_cumulative_test_pool(self):
        dev, probe = answers(24, "dev", 11), answers(24, "probe", 23)
        g = gate(list(dev), list(probe), answers(320, "res", 53), effect=0.35)
        d = g.admit(BASE_CFG, LIFT_MUT())
        assert d.verdict == Verdict.COMMIT
        rounds = d.detail["synthesis_rounds"]
        assert [r["k"] for r in rounds] == [1, 2]
        assert rounds[0]["verdict"] == "inconclusive"
        assert rounds[1]["verdict"] == "commit"
        # the test pool is cumulative across rounds
        assert rounds[0]["test_n"] < rounds[1]["test_n"]
        assert len(g.committed) == 1

    def test_abstains_when_synthesis_cannot_resolve(self):
        dev = answers(24, "dev", 11)
        g = gate(list(dev), reserve=answers(320, "res", 53), effect=0.15)
        d = g.admit(BASE_CFG, LIFT_MUT())
        assert d.verdict == Verdict.ABSTAIN_WITH_RECORD
        rounds = d.detail["synthesis_rounds"]
        assert len(rounds) == 3  # looks-1 synthesis rounds after the dev look
        assert all(r["verdict"] == "inconclusive" for r in rounds)
        assert not g.committed

    def test_dev_deck_grows_with_synthesized_items(self):
        dev = answers(24, "dev", 11)
        g = gate(list(dev), reserve=answers(320, "res", 53), effect=0.35)
        g.admit(BASE_CFG, LIFT_MUT())
        # commit at round 2, two rounds of 24 fresh items joined dev
        assert len(g.dev.items) == 24 + 48

    def test_reserve_drawn_without_replacement(self):
        dev = answers(24, "dev", 11)
        reserve = answers(320, "res", 53)
        g = gate(list(dev), reserve=reserve, effect=0.35)
        g.admit(BASE_CFG, LIFT_MUT())
        drawn_ids = {t.id for t in g.dev.items if t.id.startswith("res-")}
        remaining_ids = {t.id for t in g._reserve}
        assert len(drawn_ids) == 48
        assert not (drawn_ids & remaining_ids)

    def test_generator_callable_as_item_source(self):
        calls = []

        def generate(region_fn, n, rng):
            calls.append(n)
            out = []
            for _ in range(n):
                t = Task(
                    id=f"syn-{rng.randrange(10**6)}",
                    tags={"type": "answer"},
                    data={"p": round(0.3 + rng.random() * 0.4, 3)},
                )
                if region_fn(t):
                    out.append(t)
            return out

        dev = answers(24, "dev", 11)
        g = gate(list(dev), generate=generate, effect=0.35)
        d = g.admit(BASE_CFG, LIFT_MUT())
        assert d.verdict == Verdict.COMMIT
        assert calls  # the synthesizer was asked for fresh in-region items

    def test_no_item_source_still_abstains(self):
        dev = answers(24, "dev", 11)
        g = gate(list(dev), reserve=None, generate=None, effect=0.20)
        d = g.admit(BASE_CFG, LIFT_MUT())
        assert d.verdict == Verdict.ABSTAIN_WITH_RECORD
        assert "synthesis_rounds" not in d.detail

    def test_reserve_exhaustion_stops_drawing(self):
        dev = answers(24, "dev", 11)
        g = gate(list(dev), reserve=answers(30, "res", 53), effect=0.15)
        d = g.admit(BASE_CFG, LIFT_MUT())
        assert d.verdict == Verdict.ABSTAIN_WITH_RECORD
        rounds = d.detail["synthesis_rounds"]
        assert sum(r.get("items_drawn", 0) for r in rounds) <= 30
        # a dry reserve ends synthesis instead of re-testing the same pool
        assert rounds[-1]["reason"] == "no_fresh_items"

    def test_transfer_probe_still_gates_synthesis_commit(self):
        dev, probe = answers(24, "dev", 11), answers(24, "probe", 23, fresh=True)
        g = Gate(
            run=scripted_run(memoize_seen=(0.20, lambda t: not t.tags.get("fresh"))),
            dev=list(dev),
            probe=list(probe),
            reserve=answers(320, "res", 53),
            seed=1,
            items_per_round=24,
        )
        d = g.admit(BASE_CFG, Mutation(id="m", patch={"memoize_dev": True}, scope="all"))
        assert d.verdict == Verdict.REJECT
        assert d.detail["caught_by"] == "transfer_probe"
        # synthesis had resolved commit before the probe fired
        assert d.detail["synthesis_rounds"][-1]["verdict"] == "commit"

    def test_family_budget_exhaustion_blocks_next_member(self):
        dev = answers(24, "dev", 11)
        g = Gate(
            run=scripted_run(),
            dev=list(dev),
            reserve=answers(320, "res", 77),
            seed=1,
            items_per_round=24,
        )
        # an inert family member burns all four looks inconclusively
        d1 = g.admit(BASE_CFG, Mutation(id="i1", patch={"noop": 1}, scope="all", family="f"))
        assert d1.verdict == Verdict.ABSTAIN_WITH_RECORD
        # the family's pool is drained, the next member cannot afford look 1
        d2 = g.admit(BASE_CFG, Mutation(id="i2", patch={"noop": 2}, scope="all", family="f"))
        assert d2.verdict == Verdict.ABSTAIN_WITH_RECORD
        assert d2.detail["reason"] == "family_budget_exhausted"
        # a different family gets its own pool
        d3 = g.admit(BASE_CFG, Mutation(id="i3", patch={"noop": 3}, scope="all"))
        assert d3.detail.get("reason") != "family_budget_exhausted"

    def test_decided_member_refunds_look(self):
        dev, probe = answers(24, "dev", 11), answers(24, "probe", 23)
        g = gate(list(dev), list(probe), answers(320, "res", 53), effect=0.30)
        g.admit(
            BASE_CFG,
            Mutation(id="tk1", patch={"retrieval.top_k": 8}, scope="all", family="liftfam"),
        )
        pool = g._pools["liftfam"]
        # the decided dev look refunded its quarter, full wealth remains
        assert pool.remaining_wealth > 0.09

    def test_deterministic_across_runs(self):
        verdicts = []
        for _ in range(2):
            g = gate(answers(24, "dev", 11), reserve=answers(320, "res", 53), effect=0.20)
            d = g.admit(BASE_CFG, LIFT_MUT())
            verdicts.append((d.verdict, len(d.detail["synthesis_rounds"])))
        assert verdicts[0] == verdicts[1]


def test_generated_batches_replay_from_cache(tmp_path):
    """A G2 rerun replays the cached batch instead of calling the generator
    (an LLM forge bills per call), and reaches the same verdict."""
    from gateadapt import Gate, Mutation, Task

    calls = {"n": 0}

    def gen(region, n, rng):
        calls["n"] += 1
        return [Task(id=f"g{calls['n']}-{i}-{rng.random():.6f}", tags={"type": "a"}, data={}) for i in range(n)]

    def run(t, c):
        return 1.0 if c.get("x") and int(t.id.split("-")[1]) % 3 else 0.0

    dev = [Task(id=f"d{i}", tags={"type": "a"}, data={}) for i in range(8)]
    m = Mutation(id="m", patch={"x": True}, scope='tags.type == "a"')
    cache = str(tmp_path / "c.json")

    def admit():
        g = Gate(run=lambda t, c: run(t, c) if t.id.startswith("g") else 0.0,
                 dev=list(dev), generate=gen, draws=1, cache_path=cache, name="r")
        return g.admit({}, m)

    first = admit()
    n_first = calls["n"]
    assert n_first >= 1 and first.detail.get("synthesis_rounds")
    second = admit()
    assert calls["n"] == n_first  # no new generator calls
    assert second.verdict == first.verdict and second.detail["p"] == first.detail["p"]


def test_pre_06_flat_cache_still_loads(tmp_path):
    import json as _json

    from gateadapt.cache import EpisodeCache

    p = tmp_path / "old.json"
    p.write_text(_json.dumps({"run|abc|def": [1.0, 0.0]}), encoding="utf-8")
    c = EpisodeCache(p)
    assert c._data == {"run|abc|def": [1.0, 0.0]} and c.generated == {}
    c.save()
    assert set(_json.loads(p.read_text(encoding="utf-8"))) == {"episodes", "generated"}
    assert EpisodeCache(p)._data == {"run|abc|def": [1.0, 0.0]}


def test_round_with_no_fresh_items_refunds_and_stops():
    """A generator that only repeats known items yields nothing new; that
    round must not spend alpha re-testing the old pool."""
    from gateadapt import Gate, Mutation, Task

    dev = [Task(id=f"d{i}", tags={"type": "a"}, data={}) for i in range(8)]
    g = Gate(run=lambda t, c: 0.0, dev=list(dev), draws=1,
             generate=lambda region, n, rng: list(dev))  # every id already known
    d = g.admit({}, Mutation(id="m", patch={"x": True}, scope='tags.type == "a"', family="f"))
    assert d.detail["synthesis_rounds"] == [{"k": 1, "reason": "no_fresh_items"}]
    pool = g._pools["f"]
    assert abs(pool._spent - pool.wealth / pool.looks) < 1e-12  # only the dev look stays spent


def test_generator_may_return_mappings(tmp_path):
    """JSON-minded generators can return {'id': ...} mappings; they coerce
    to Tasks under the same shape the batch cache rehydrates."""
    from gateadapt import Gate, Task

    def gen(region, n, rng):
        return [{"id": f"m{i}", "tags": {}, "data": {"x": i}} for i in range(n)]

    dev = [Task(id=f"d{i}", tags={}, data={}) for i in range(16)]
    g = Gate(run=lambda t, c: 0.5, dev=dev, generate=gen, draws=1)
    fresh = g._draw_fresh(lambda t: True, 4, g._rng("x"))
    assert len(fresh) == 4 and all(isinstance(t, Task) for t in fresh)
    assert fresh[0].data == {"x": 0}


def test_generator_bad_item_type_is_clean_agent_error(tmp_path):
    """A generator returning anything else is the user's code failing:
    AgentError (CLI exit 4), never a traceback masquerading as reject."""
    from gateadapt import Gate, Task
    from gateadapt.errors import AgentError

    def gen(region, n, rng):
        return [{"no_id_here": 1}]

    dev = [Task(id=f"d{i}", tags={}, data={}) for i in range(16)]
    g = Gate(run=lambda t, c: 0.5, dev=dev, generate=gen, draws=1)
    import pytest

    with pytest.raises(AgentError, match="must"):
        g._draw_fresh(lambda t: True, 4, g._rng("x"))


def test_generator_mapping_field_types_validated():
    """A mapping with an 'id' but string tags or list data used to crash
    downstream in scope evaluation, outside any guard, exit 1. Bad field
    types are the user's generator failing: AgentError, exit 4."""
    from gateadapt import Gate, Task
    from gateadapt.errors import AgentError

    dev = [Task(id=f"d{i}", tags={}, data={}) for i in range(16)]
    for bad in ({"id": "x", "tags": "x"}, {"id": "x", "data": [1]}, {"id": "x", "tags": [1]}):
        def gen(region, n, rng, bad=bad):
            return [bad]

        g = Gate(run=lambda t, c: 0.5, dev=dev, generate=gen, draws=1)
        import pytest

        with pytest.raises(AgentError, match="must be a mapping"):
            g._draw_fresh(lambda t: True, 4, g._rng("x"))


def test_generator_mapping_falsy_id_rejected():
    from gateadapt import Gate, Task
    from gateadapt.errors import AgentError

    def gen(region, n, rng):
        return [{"id": "", "tags": {}}]

    dev = [Task(id=f"d{i}", tags={}, data={}) for i in range(16)]
    g = Gate(run=lambda t, c: 0.5, dev=dev, generate=gen, draws=1)
    import pytest

    with pytest.raises(AgentError, match="id"):
        g._draw_fresh(lambda t: True, 4, g._rng("x"))
