"""Live agent: an LLM behind the same `run(task, config) -> score` contract
as the toy agent. Wire it once, then `gateadapt admit` measures real
episodes, a mutation's patch (system_prompt / prompt_suffix / temperature /
model) reaches the served model per call.

Key comes from NVIDIA_API_KEY, or a one-line keyfile at
GATEADAPT_NVAPI_KEYFILE. Rate limit hard-capped under the provider's
40 rpm tier (default 36).

    gateadapt admit examples/mutations/strict_answers.yaml \
        --config examples/config.yaml \
        --tasks examples/tasks_live_dev.jsonl \
        --probe examples/tasks_live_probe.jsonl \
        --run examples/live_agent.py:run \
        --draws 1 --ledger live_ledger.jsonl --cache live_episodes.json
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gateadapt.live import exact_match, live_run  # noqa: E402
from gateadapt.llm import NvidiaNIMClient, client_from_keyfile  # noqa: E402


def build_llm(model: str | None = None) -> NvidiaNIMClient:
    # temperature=0 keeps episodes deterministic, the eval's default;
    # ambient params are namespaced into the cache key, so overriding via
    # env never silently serves stale episodes
    temperature = float(os.environ.get("GATEADAPT_LLM_TEMPERATURE", "0"))
    # the provider can throttle below its nominal 40 rpm under sustained use
    max_rpm = int(os.environ.get("GATEADAPT_MAX_RPM", "36"))
    pricing: dict[str, float] = {}
    for env_k, kw in (
        ("GATEADAPT_INPUT_COST_PER_1M", "input_cost_per_1m"),
        ("GATEADAPT_OUTPUT_COST_PER_1M", "output_cost_per_1m"),
        ("GATEADAPT_COST_PER_CALL_USD", "cost_per_call_usd"),
    ):
        if os.environ.get(env_k):
            pricing[kw] = float(os.environ[env_k])
    if os.environ.get("NVIDIA_API_KEY"):
        return NvidiaNIMClient.from_env(
            model=model or "nvidia/nemotron-3-ultra-550b-a55b",
            max_rpm=max_rpm,
            temperature=temperature,
            **pricing,
        )
    keyfile = os.environ.get("GATEADAPT_NVAPI_KEYFILE")
    if not keyfile:
        raise RuntimeError(
            "set NVIDIA_API_KEY or GATEADAPT_NVAPI_KEYFILE to a one-line keyfile"
        )
    return client_from_keyfile(
        keyfile,
        model=model or "nvidia/nemotron-3-ultra-550b-a55b",
        max_rpm=max_rpm,
        temperature=temperature,
        **pricing,
    )


_NUMBER_WORDS = {
    w: str(i)
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}


def harness_output(text: str, config: dict) -> str:
    """The harness's output stage. With `normalize_numbers`, a one-word
    number answer ("Two") becomes digits ("2"). It only touches one-word
    replies, so on its own it can't fix a verbose answer, it helps only
    once something else makes the model answer in a single word."""
    if config.get("normalize_numbers"):
        word = text.strip().strip(".!").lower()
        if word in _NUMBER_WORDS:
            return _NUMBER_WORDS[word]
    return text


llm = build_llm(os.environ.get("GATEADAPT_LLM_MODEL"))
run = live_run(llm, exact_match(), postprocess=harness_output)


def generate(region_fn, n, rng):
    """Optional live synthesis source for G2: mint in-region tasks."""
    from gateadapt.live import llm_generate

    return llm_generate(
        llm,
        describe=lambda fn: (
            "short factual QA tasks tagged tags.type='answer' (gold = the "
            "short answer string) or unanswerable tasks tagged "
            "tags.type='refusal' (context that lacks the answer, gold "
            "exactly 'REFUSE')"
        ),
    )(region_fn, n, rng)


if __name__ == "__main__":
    # smoke: one call, prints the raw response, run manually, ~1 request
    import json

    from gateadapt.models import Task

    t = Task(id="smoke", tags={}, data={"question": "What is 2+2?", "gold": "4"})
    print(json.dumps({"score": run(t, {}), "model": llm.model}))
