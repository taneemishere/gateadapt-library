# Quickstart and lifecycle walkthrough

You can exercise the full `G0`-`G3` pipeline on the bundled deterministic toy agent with no API key, then point the same CLI at a hosted LLM. If you already have pre-recorded eval logs from Inspect AI, promptfoo, Harbor, or pytest, see [Eval runners and guardrails](runners-and-guardrails.md).

## Local toy agent (no API key)

After `pip install gateadapt`, run `gateadapt init` once in an empty directory to unpack the bundled examples (skip `init` in a clone of this repo, where `examples/` already exists and re-running `init` exits `2`). No API key or external inference is needed.

```bash
gateadapt init                   # writes ./examples once in an empty directory
```

Run an admission check on `refusal_contract.yaml`.

```bash
gateadapt admit examples/mutations/refusal_contract.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl \
    --run examples/toy_agent.py:run \
    --ledger ledger.jsonl
```

```
verdict: abstain_with_record
  region: 24/48 items · paired diff +0.208 (se 0.085, p 0.0625) · wins 5 losses 0
  95% CI: [-0.009, +0.394]
  underpowered: have 24 in-scope · need ~1 more decisive pair, best case at ±0.21
```

The simulated effect is planted, but this sample does not certify it. Five wins and zero losses is too few discordant pairs at this alpha, so the gate asks for more evidence. The interval includes 0 because its zero-facing bound is inverted from the deciding statistical test at the look's own level, so the interval and p-value agree on the statistical test (guardrails and `min_n` are checked separately). The exit code is `3` (unknown, not passed).

Next, run a fresh admission with a reserve deck so G2 synthesis can draw fresh in-scope items (this example omits `--ledger`, so it starts fresh rather than continuing `ledger.jsonl` above).

```bash
gateadapt admit examples/mutations/refusal_contract.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl \
    --reserve examples/tasks_reserve.jsonl \
    --run examples/toy_agent.py:run
```

```
verdict: commit
  fresh test pool: 24 items · paired diff +0.292 (se 0.095, p 0.0156) · wins 7 losses 0
  97.5% CI: [+0.020, +0.522]
  synthesis round 1: drew 24 fresh · test pool 12 · diff +0.250 (p 0.2500 @ α 0.025) · inconclusive
  synthesis round 2: drew 24 fresh · test pool 24 · diff +0.292 (p 0.0156 @ α 0.025) · commit
```

The other bundled demo mutations cover the rest of the verdict space.

| mutation | verdict | why |
|---|---|---|
| `refusal_contract.yaml` | `abstain_with_record`, then `commit` with `--reserve` | +0.21 on refusals, too few discordant pairs alone |
| `always_answer.yaml` | `reject` | -0.21 paired diff, 0 wins 10 losses |
| `topk_boost.yaml` | `abstain_with_record` | +0.04 on 24 items, underpowered |
| `prune_hits.yaml` | `scope_correct` | helps only `tags.domain == "acme"` |
| `memoize_dev.yaml` | `reject` | helps dev, harms fresh items, so the transfer probe catches it |
| `answer_lift.yaml` | `commit` (via G2) | underpowered on dev, synthesis resolves it |

`answer_lift` shows G2 on a uniform effect. The gain is too small to certify at dev scale, so the gate draws fresh items and resolves it on the cumulative test pool without narrowing the scope.

```bash
gateadapt admit examples/mutations/answer_lift.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl \
    --reserve examples/tasks_reserve.jsonl \
    --items-per-round 96 \
    --run examples/toy_agent.py:run
```

```
verdict: commit
  fresh test pool: 48 items · paired diff +0.146 (se 0.051, p 0.0156) · wins 7 losses 0
  97.5% CI: [+0.010, +0.273]
  synthesis round 1: drew 96 fresh · test pool 48 · diff +0.146 (p 0.0156 @ α 0.025) · commit
```

The verdict rests on the fresh test pool, so that is the measurement the first line prints. Without a reserve deck, pass `--generate examples/toy_agent.py:generate`, a callable `(region_fn, n, rng) -> [Task]` that mints in-region items.

## Lifecycle story (G3)

`gateadapt sequence` feeds a stream of mutations through one persistent gate in the order given.

```bash
gateadapt sequence \
    examples/mutations/needs_pair_a.yaml \
    examples/mutations/needs_pair_b.yaml \
    --config examples/config.yaml --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl --run examples/toy_agent.py:run
```

```
needs-pair-a:
verdict: abstain_with_record        # inert alone, so it is deferred, not dead
  region: 48/48 items · paired diff +0.000 (se 0.000, p 1.0000) · wins 0 losses 0
  95% CI: [-0.055, +0.055]
  underpowered: have 48 in-scope · need ~6 more decisive pairs, best case at ±0.05
needs-pair-b:
verdict: commit
  region: 48/48 items · paired diff +0.208 (se 0.059, p 0.0020) · wins 10 losses 0
  95% CI: [+0.080, +0.332]
  transfer probe: pass
  lifecycle: promoted deferred needs-pair-a (conditional gain +0.208 with needs-pair-b)
```

The exit code reports where each artifact ended. Both end committed here, so `sequence` exits `0`. `needs-pair-a` was an interaction arriving before its partner. When `needs-pair-b` commits, the gate measures `needs-pair-a` conditionally and promotes it without spending a budgeted look.

Cancelling pairs are caught too.

```bash
gateadapt sequence examples/mutations/conflict_a.yaml examples/mutations/conflict_b.yaml \
    --config examples/config.yaml --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl --run examples/toy_agent.py:run
```

```
conflict-a:
verdict: commit
  region: 48/48 items · paired diff +0.208 (se 0.059, p 0.0020) · wins 10 losses 0
  95% CI: [+0.080, +0.332]
  transfer probe: pass
conflict-b:
verdict: reject
  region: 48/48 items · paired diff +0.208 (se 0.059, p 0.0020) · wins 10 losses 0
  95% CI: [+0.080, +0.332]
  caught by: transfer_probe (no_transfer: probe diff +0.000 on 48 items)
```

On top of `conflict-a`, `conflict-b` still gains on dev, but fresh items show nothing, so the transfer probe rejects it before commit. When an already-committed cancelling pair is later probed with an adequate fresh probe deck and sufficient overlap, the G3 four-arm interaction check sees the joint score fall below the additive expectation and revokes both (`lifecycle: revoked conflict-a (interaction_conflict)`). Admission without a probe deck skips that four-arm interaction check.

## Live LLM episodes

The same gate drives a real model. `gateadapt.live` adapts any client implementing `.chat(messages, **overrides) -> str` to the `run(task, config)` contract. `gateadapt.llm` ships a stdlib OpenAI-compatible client with a token-bucket rate limiter (default 36 rpm, paced before each call's retry loop), transient retries printed to stderr, and a 600-second wall-clock deadline per HTTP request attempt (retries and backoff can extend the full `.chat()` call). A mutation's `patch` reaches the wire per call, supporting `system_prompt`, `prompt_suffix`, `temperature`, `max_tokens`, `seed`, and `model`.

```bash
gateadapt admit examples/mutations/strict_answers.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_live_dev.jsonl \
    --probe examples/tasks_live_probe.jsonl \
    --run examples/live_agent.py:run \
    --draws 1 --ledger live_ledger.jsonl --cache live_episodes.json
```

```
verdict: abstain_with_record
  region: 8/16 items · paired diff +0.625 (se 0.183, p 0.0625) · wins 5 losses 0
  95% CI: [-0.027, +1.000]
  underpowered: have 8 in-scope · need ~1 more decisive pair, best case at ±0.62
```

That historical run used `nvidia/nemotron-3-ultra-550b-a55b` via NVIDIA NIM (`NVIDIA_API_KEY` or `GATEADAPT_NVAPI_KEYFILE`), taking 16 API calls and 36 seconds (timings and outcomes on hosted endpoints vary over time). The model's verbose `"2 + 2 = 4"` fails `exact_match("4")`. The output contract fixes 5 of 8 answer items, which is still too few discordant pairs to commit. The episode cache keys each call by `(namespace, task, config, slot)` fingerprint, so replaying the exact same run from cache avoided provider calls and printed the same verdict.

Temperature 0 is not bitwise deterministic on a hosted endpoint. The same mutation fixed 4 of 8 items on 2026-11-19 and 5 of 8 on 2026-11-21. Pairing both arms on the same items and requiring discordant pairs handles that drift.

Each row below comes from a historical v0.6 run on 2026-11-22 with `nvidia/nemotron-3-ultra-550b-a55b`, temperature 0, and `--draws 1`, each mutation on a fresh ledger and cache.

| live mutation | verdict | evidence |
|---|---|---|
| `strict_answers` | `abstain_with_record` | +0.625 on answers, 5 wins 0 losses, p=0.0625 |
| `refusal_contract_live` | `commit` | +1.000 on refusals, 8 wins 0 losses, p=0.0078, transfer probe pass |
| `single_word` | `commit` | +0.875 on answers, 7 wins 0 losses, p=0.0156, transfer probe pass |
| `context_only` | `scope_correct` | declared `all`, narrowed to `tags.type == "refusal"` (inside +1.000 on 8, outside +0.000 on 8) |
| `refuse_if_unsure` | `scope_correct` | declared `all`, narrowed to `tags.type == "refusal"` the same way |
| `temp_tune` | `abstain_with_record` | +0.000 on 8 items, 0 wins 0 losses |
| `terse_check` | `abstain_with_record` | +0.000 on 8 items, 0 wins 0 losses |
| `live_unknown` | `abstain_with_record` | +0.000 on its own; the verbose baseline already fails every answer item |
| `brief_answer` | `commit` via G2 | one round of 22 LLM-minted items, fresh test pool of 11 at +0.636, 7 wins 0 losses, p=0.0156 at alpha 0.025 |
| sequence, then `live_unknown` | `reject` | stacked on committed `single_word`, -0.875, 0 wins 7 losses, p=0.0156 |

Running `refusal_contract_live`, `strict_answers`, `single_word`, and `live_unknown` in sequence committed, deferred, committed, and rejected. When `single_word` committed, the deferred `strict_answers` was re-measured against it and stayed deferred. `gateadapt audit` on the probe deck kept both commits, and `gateadapt status` rebuilt those states from the ledger.

G3 conditional promotion also runs live. `normalize_numbers` converts one-word number replies (`"Two"`) into digits (`"2"`). On verbose answers it does nothing, so it abstains and sits on the deferred queue until `single_word_pair` commits and promotes it.

```bash
gateadapt sequence \
    examples/mutations/normalize_numbers.yaml \
    examples/mutations/single_word_pair.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_live_pair_dev.jsonl \
    --probe examples/tasks_live_pair_probe.jsonl \
    --run examples/live_agent.py:run --draws 1 \
    --ledger pair_ledger.jsonl
```

```
normalize_numbers:
verdict: abstain_with_record
  region: 16/16 items · paired diff +0.000 (se 0.000, p 1.0000) · wins 0 losses 0
  95% CI: [-0.154, +0.154]
  underpowered: have 16 in-scope · need ~6 more decisive pairs, best case at ±0.05
single_word_pair:
verdict: commit
  region: 16/16 items · paired diff +0.625 (se 0.125, p 0.0020) · wins 10 losses 0
  95% CI: [+0.239, +0.901]
  transfer probe: pass
  lifecycle: promoted deferred normalize_numbers (conditional gain +0.250 with single_word_pair)
```

`gateadapt status --ledger pair_ledger.jsonl` then reports `normalize_numbers conditional partner=single_word_pair`. If `single_word_pair` is later revoked, the orphan check revokes `normalize_numbers` too.

### Live client environment and caching

- `GATEADAPT_MAX_RPM` sets the client rate limit (for example `12` when a provider throttles below 40 rpm, or higher if your tier allows it).
- `GATEADAPT_LLM_TEMPERATURE` overrides the live example default temperature (`0`).
- `GATEADAPT_LLM_MODEL` switches the target model (and `NIM_MODEL` can override the model when using the environment-key path). `GATEADAPT_INPUT_COST_PER_1M`, `GATEADAPT_OUTPUT_COST_PER_1M`, and `GATEADAPT_COST_PER_CALL_USD` configure provider pricing in `examples/live_agent.py`.
- Episode caches are namespaced by `run.__qualname__`, `RunSurface.name`, ambient client settings (model, temperature, seed, `max_tokens`), and a hash of the agent's code (`--run` file plus anything passed with `--code PATH`), and keyed per `(task, config, slot)`. `--name` pins the cache namespace manually. G2 batches from `--generate` are cached too.

```python
from gateadapt import Gate
from gateadapt.llm import NvidiaNIMClient        # or any client with .chat(messages, **overrides) -> str
from gateadapt.live import live_run, exact_match, llm_judge, llm_generate

llm = NvidiaNIMClient.from_env(max_rpm=36)      # paced before each call's retry loop
run = live_run(llm, exact_match())              # or contains(), predicate(fn), llm_judge(llm)
gate = Gate(run=run, dev=..., probe=..., generate=llm_generate(llm, describe="..."))
```

## Other CLI commands

```bash
gateadapt replay --model both                  # local AutoHarness history replay (no API key)
gateadapt power --effect 0.10                  # how many in-scope tasks a verdict needs
gateadapt power --effect 0.10 --tasks examples/tasks_dev.jsonl --scope 'tags.type == "answer"'
gateadapt status --ledger ledger.jsonl         # lifecycle state of every artifact in the log
```
