# Eval runners, multi-trial stats, non-inferiority, and guardrails

## Offline comparison (`compare`) and external runners (`--cmd`)

If you already run evals with Inspect AI, promptfoo, Harbor, pytest (via CTRF output such as `pytest-ctrf`, not JUnit XML), or a custom script, you do not need to rewrite your agent as a Python `run(task, config)` function. Pass two pre-recorded runs to `gateadapt compare` and the same statistical gate (exact McNemar, sign-flip permutation, or z-test, level-matched CI, scope narrowing, transfer probe, G2 reserve synthesis, and family alpha budgets) decides on them.

```bash
gateadapt compare baseline.eval candidate.eval                # Inspect AI (.eval zip or .json)
gateadapt compare base.json cand.json --scorer accuracy       # promptfoo JSON/JSONL
gateadapt compare jobs/base_run jobs/cand_run --pass-k 3      # Harbor job dirs or result.json
gateadapt compare base.jsonl cand.jsonl --scope 'tags.type == "refusal"'
gateadapt compare base.csv cand.csv --tasks tasks.jsonl --probe-base p_base.csv --probe-cand p_cand.csv
```

Supported formats are auto-detected, or selected explicitly with `--format`.

- `jsonl` (and JSON arrays). Reads `score`, `passed`, `trials` arrays, `cost_usd`, `latency_ms`, `violations`, and `tags`.
- `csv`. Tabular per-task scores with optional telemetry columns.
- `inspect`. `.eval` zip archives or `.json` files, including multi-epoch logs.
- `promptfoo`. JSON or JSONL exports, including multi-repeat runs per `(promptIdx, provider)`.
- `harbor`. Harbor job directories or summary `result.json`, including multi-trial jobs.
- `ctrf`. CTRF JSON from `pytest-ctrf` and other CTRF reporters.

By default `compare` requires both runs to cover the exact same task IDs so dropped tasks cannot skew a verdict. Pass `--intersect` to pair on shared IDs explicitly. Pass `--json` for machine-readable output or `--ledger ledger.jsonl` to record verdicts and enforce family alpha budgets.

### Multi-trial per case (`--trials k` and `--pass-k K`)

- **Live runs (`admit`, `sequence`, `audit`).** Pass `--trials k` to run `k` paired draws per task while keeping the task as the paired inferential unit (`n = len(tasks)`, never `sum(k_i)`).
- **Offline `compare`.** Per-trial arrays are preserved automatically from `jsonl`, Inspect AI multi-epoch logs, Harbor multi-trial job directories, and promptfoo repeats. Unequal baseline and candidate trial counts on any task fail closed with `InputError` (exit `2`).
- **Informational `pass@k` and `pass^k`.** Pass `--pass-k K` to report unbiased Chen et al. (2021) `pass@k` and `pass^k` on paired binary `{0, 1}` tasks with at least `k` trials. These numbers are informational only and never change the verdict.

### External command runner (`--cmd`)

For non-Python agents (TypeScript, Go, Rust, or shell wrappers) driven live through `admit`, `sequence`, or `audit`, pass `--cmd` in place of `--run`.

```bash
gateadapt admit mutation.yaml --config config.yaml --tasks dev.jsonl \
    --cmd "node eval_one.mjs" --code src/ --cache episodes.json
```

GateAdapt writes one JSON line to stdin (`{"task": ..., "config": ...}`) and reads a score in `[0, 1]` from stdout (`{"score": 1.0}`, `{"passed": true}`, or a bare number; optional `cost_usd`, `latency_ms`, and `violations` fields are accepted too). A non-zero exit, timeout, or invalid stdout exits `4` (never `1`).

In Python, `compare_runs(base, cand, ...)`, `load_eval_run(path)`, and `command_run(cmd)` expose the same adapters directly.

## Non-inferiority mode and guardrails

Default mode (`--mode superiority`) tests whether quality went up. For model-tier downgrades, refactors, and latency or prompt cleanups, pass `--mode non-inferior --margin 0.02` to test whether quality stayed within the margin (lower confidence bound above `-margin`). The lower bound is inverted from `non_inferiority_p`, using exact Clopper-Pearson for zero-win/zero-loss binary panels, a boundary-guarded Tango score interval for mixed binary panels, and Maurer-Pontil empirical Bernstein for continuous bounded scores in `[-1, 1]` or multi-trial per-task means.

```bash
gateadapt compare prod.jsonl cheaper_model.jsonl \
    --mode non-inferior --margin 0.02 \
    --max-cost 0.005 --max-p95-latency-ms 400 \
    --zero-tolerance pii_leak --zero-tolerance blocked_tool
```

Guardrails work in both superiority and non-inferiority modes, and on live `--run` or `--cmd` agents that return `{"score": 1.0, "cost_usd": 0.002, "latency_ms": 180, "violations": []}`.

- `--max-cost USD` and `--max-cost-increase-pct PCT` cap candidate mean cost per task (absolute or relative to baseline).
- `--max-p95-latency-ms MS` and `--max-latency-increase-pct PCT` cap candidate p95 tail latency.
- `--zero-tolerance RULE` (repeatable, or `*` for any violation) checks matching candidate violation labels reported by the runner or present in supported logs, including measured probe records. Missing labels are not evidence of safety; GateAdapt does not detect violations itself.
- When a cost or latency limit is configured, both arms must provide valid nonnegative values for that metric on every measured pair. Partial, missing, `NaN`, or negative values exit `2` and spend no alpha. Offline `compare` preflights all supplied in-scope dev, probe, and reserve pairs before measurement.
- The NI transfer probe can veto on a guardrail breach or statistically significant margin-exceeding harm (upper bound below `-margin`). With fewer than four paired probe items it does not statistically veto on quality (configured guardrails still run on available pairs), and it is not a second NI certification.

## Hard pre-dispatch spend caps (`--budget-usd`)

On live `admit`, `sequence`, and `audit` runs, `--budget-usd USD` enforces a thread-safe pre-dispatch cumulative spend cap across `--workers N`.

```bash
gateadapt admit mutation.yaml --config config.yaml --tasks dev.jsonl \
    --run agent.py:run --workers 4 --cache episodes.json \
    --budget-usd 2.50 --max-call-cost-usd 0.02
```

- **Pre-dispatch reservation and cache flush.** Every call reserves its conservative ceiling before dispatch. When remaining budget cannot cover the next call, GateAdapt stops immediately, flushes completed episodes to `--cache`, spends zero alpha, and exits `4` (`AgentError`) so reruns resume without paying twice.
- **Provider pricing (`ChatClient`).** `ChatClient` accepts `input_cost_per_1m`, `output_cost_per_1m`, `cost_per_call_usd`, and per-model `model_pricing` (validated upfront; invalid rates exit `2`). Under `--budget-usd`, token-priced calls require explicit `max_tokens >= 1`, conservatively bound the full serialized `messages` payload, reject unpriced overridden `model` patches before dispatch, and retain the conservative reservation if provider `usage` is missing or a retry fails.
- **Custom runners and generators.** Custom `--run` and `--cmd` runners require `--max-call-cost-usd USD` under positive `--budget-usd`, and custom `--generate` callbacks require `--max-generate-cost-usd USD`.
