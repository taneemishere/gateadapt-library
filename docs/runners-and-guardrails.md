# Eval runners, multi-trial stats, non-inferiority, and guardrails

## Offline comparison (`compare`) and external runners (`--cmd`)

If you already run evals with Inspect AI, promptfoo, Harbor, pytest (via CTRF JSON such as `pytest-json-ctrf`, not JUnit XML), or a custom script, you do not need to rewrite your agent as a Python `run(task, config)` function. Pass two pre-recorded runs to `gateadapt compare` and the paired statistical gate decides on them.

A bare `gateadapt compare` runs the paired statistical test and any configured guardrails with no transfer probe, no reserve synthesis, and no ledger. Supply paired, ID-disjoint `--probe-base`/`--probe-cand` or `--reserve-base`/`--reserve-cand` files to enable the transfer probe or G2 reserve synthesis, and pass `--ledger ledger.jsonl` to record verdicts and enforce `--family` alpha budgets. Scope narrowing (`SCOPE_CORRECT`) is a superiority-mode path.

```bash
gateadapt compare logs/base.json logs/cand.json --format inspect      # Inspect AI (.json or .eval zip)
gateadapt compare base.json cand.json --format promptfoo --pass-k 3   # promptfoo JSON/JSONL
gateadapt compare jobs/base_run jobs/cand_run --format harbor --pass-k 3
gateadapt compare base.json cand.json --format ctrf                   # pytest-json-ctrf
gateadapt compare base.jsonl cand.jsonl --scope 'tags.type == "refusal"'
gateadapt compare base.csv cand.csv --tasks tasks.jsonl --probe-base p_base.csv --probe-cand p_cand.csv
```

Standard exports are auto-detected. When in doubt, pass `--format` explicitly (the chosen format applies to all supplied paths). Add `--scorer` only when selecting a named metric that is present on every row (or `name.key` for composite Inspect scores).

- **`jsonl` (and JSON arrays).** Reads `score`, `passed`, `trials` arrays, `cost_usd`, `latency_ms`, `violations`, and `tags`.
- **`csv`.** Tabular per-task scores with optional telemetry columns.
- **`inspect`.** Reads native `.eval` zip archives (Deflate or Zstandard ZIP method 93, supported via `zstandard` on Python `< 3.14` and stdlib on 3.14+) or JSON logs exported with `inspect eval ... --log-format json`. Auto-detection of Inspect JSON expects `samples` plus `eval` or `version`. Multi-epoch logs pair on stable sample IDs with matched epoch counts. Native token usage is not automatically priced; supply `metadata.cost_usd` on every trial when using `--max-cost`, and `metadata.latency_ms` or `total_time` (seconds) when using latency caps.
- **`promptfoo`.** Reads JSON (`results.results`) or JSONL exports. Export one prompt/provider per file with matching cases and repeat counts across arms. Set a unique stable `metadata: {id: ...}` on each configured test before editing, reordering, or repeating tests so pairing stays explicit. When `metadata.id` is omitted, GateAdapt groups repeated rows by canonical test-case identity only when repeat metadata is present (JSON `config.evaluateOptions.repeat` or `runtimeOptions.repeat`, or per-row `testCase.options.repeat` or multi-value `repeatIndex` in JSONL) and fails closed if distinct configured tests collide in a repeat group; without repeat metadata, distinct `testIdx` rows stay distinct tasks. Flat `{"results": [...]}` JSON without `evalId` or JSONL without `testIdx` needs `--format promptfoo`.
- **`harbor`.** Pass one Harbor job directory per arm (preserving per-trial `result.json` or verifier rewards) when you need both scores and telemetry. A job-level summary `result.json` with `stats.evals[*].reward_stats` buckets works for scores only, carries no cost or latency telemetry (exiting `2` under `--max-cost` or latency caps), and must not be confused with an individual trial `result.json`. Multiple `stats.evals` blocks sharing a task ID are refused.
- **`ctrf`.** CTRF JSON from `pytest-json-ctrf` (`pip install pytest-json-ctrf`, `pytest --ctrf report.json`) and other CTRF reporters, not JUnit XML. Uses CTRF `id` or `name`, accepts no `--scorer` or repeat grouping, and drops `skipped`/`pending` cases (so an asymmetric skip causes a task-set mismatch unless you intentionally pass `--intersect`). Let ordinary test-failure exit `1` reach comparison while keeping collection/internal errors as failures.

By default `compare` requires both runs to cover the exact same task IDs so dropped tasks cannot skew a verdict. Pass `--intersect` to pair on shared IDs explicitly. Pass `--json` for machine-readable output or `--ledger ledger.jsonl` to persist verdicts and enforce shared `--family` alpha budgets.

### Multi-trial per case (`--trials k` and `--pass-k K`)

- **Live runs (`admit`, `sequence`, `audit`).** Pass `--trials k` to run `k` paired draws per task while keeping the task as the paired inferential unit (`n = len(tasks)`, never `sum(k_i)`).
- **Offline `compare`.** Per-trial arrays are preserved automatically from `jsonl`, Inspect AI multi-epoch logs, Harbor multi-trial job directories and summaries, and promptfoo repeats. Unequal baseline and candidate trial counts on any task fail closed with `InputError` (exit `2`).
- **Informational `pass@k` and `pass^k`.** Pass `--pass-k K` (with `K >= 2`) to report unbiased Chen et al. (2021) `pass@k` and `pass^k` on paired binary `{0, 1}` multi-trial tasks with at least `K` trials (`K = 1` prints trial counts only). These numbers are informational only and never change the verdict.

### External command runner (`--cmd`)

For non-Python agents (TypeScript, Go, Rust, or shell wrappers) driven live through `admit`, `sequence`, or `audit`, pass `--cmd` in place of `--run`.

```bash
gateadapt admit mutation.yaml --config config.yaml --tasks dev.jsonl \
    --cmd "node eval_one.mjs" --code src/ --cache episodes.json
```

GateAdapt writes one JSON line to stdin (`{"task": ..., "config": ...}`) and reads a score in `[0, 1]` from stdout (`{"score": 1.0}`, `{"passed": true}`, or a bare number; optional `cost_usd`, `latency_ms`, and `violations` fields are accepted too). A non-zero exit, timeout, or invalid stdout score exits `4` (never `1`); a valid score paired with invalid telemetry such as negative `cost_usd` exits `2`.

In Python, `compare_runs(base, cand, ...)`, `load_eval_run(path)`, and `command_run(cmd)` expose the same adapters directly.

## Non-inferiority mode and guardrails

Default mode (`--mode superiority`) tests whether quality went up. For model-tier downgrades, refactors, and latency or prompt cleanups, pass `--mode non-inferior --margin 0.02` to test whether quality stayed within the margin (two-sided `(1 - alpha)` lower confidence bound above `-margin`, matching one-sided `non_inferiority_p < alpha / 2`, plus `n >= min_n`). The lower bound uses exact Clopper-Pearson on zero-win binary panels (and zero-loss upper bounds by symmetry), a boundary-guarded Tango score interval for mixed binary panels, and a Waudby-Smith & Ramdas (2024) diversified betting martingale for continuous bounded scores in `[-1, 1]` or multi-trial per-task means (falling back to Maurer-Pontil empirical Bernstein only if per-item scores are omitted). When the requested margin cannot be certified at the current `n` even at zero difference, `ABSTAIN` prints an `infeasible margin` line showing the smallest certifiable margin at `n` and the minimum `n` needed for the requested margin.

```bash
gateadapt compare prod.jsonl cheaper_model.jsonl \
    --mode non-inferior --margin 0.02 \
    --max-cost 0.005 --max-p95-latency-ms 400 \
    --zero-tolerance pii_leak --zero-tolerance blocked_tool
```

Guardrails work in both superiority and non-inferiority modes, and on live `--run` or `--cmd` agents that return `{"score": 1.0, "cost_usd": 0.002, "latency_ms": 180, "violations": []}`.

- `--max-cost USD` and `--max-cost-increase-pct PCT` cap candidate mean cost per task (absolute or relative to baseline).
- `--max-p95-latency-ms MS` and `--max-latency-increase-pct PCT` cap candidate p95 tail latency, computed across normalized per-task latencies rather than raw individual trials.
- `--zero-tolerance RULE` (repeatable, or `*` for any violation) checks matching candidate violation labels reported by the runner or present in supported logs, including measured probe records. Missing labels are not evidence of safety; GateAdapt does not detect violations itself.
- When a cost or latency limit is configured, both arms must provide valid finite nonnegative values for that metric on every trial of every measured task. Partial-trial, missing, `NaN`, or negative values fail closed with exit `2` and spend no alpha. Offline `compare` preflights all supplied in-scope dev, probe, and reserve pairs before measurement.
- The NI transfer probe can veto on a guardrail breach or statistically significant margin-exceeding harm (upper bound below `-margin`). With fewer than four paired probe items it does not statistically veto on quality (configured guardrails still run on available pairs), and it is not a second NI certification.

## Hard pre-dispatch spend caps (`--budget-usd`)

On live `admit`, `sequence`, and `audit` runs, `--budget-usd USD` enforces a thread-safe pre-dispatch cumulative spend cap across `--workers N`.

```bash
gateadapt admit mutation.yaml --config config.yaml --tasks dev.jsonl \
    --run agent.py:run --workers 4 --cache episodes.json \
    --budget-usd 2.50 --max-call-cost-usd 0.02
```

- **Pre-dispatch reservation and cache flush.** Every call reserves its conservative ceiling before dispatch. When remaining budget cannot cover the next call, GateAdapt stops cleanly, flushes completed episodes to `--cache`, rolls back the current admission's buffered alpha (leaving earlier completed admissions in a `sequence` intact), and exits `4` (`AgentError`) so reruns skip already saved episodes. Killing a process with a signal such as `SIGTERM` can still lose episodes completed since the last flush.
- **Provider pricing (`ChatClient`).** `ChatClient` accepts `input_cost_per_1m`, `output_cost_per_1m`, `cost_per_call_usd`, and per-model `model_pricing` (validated upfront; invalid CLI/direct pricing exits `2`). Under `--budget-usd`, token-priced calls require explicit `max_tokens >= 1`, conservatively bound the full serialized `messages` payload, reject unpriced overridden `model` patches before dispatch, and retain the conservative reservation if provider `usage` is missing or a retry fails.
- **Custom runners and generators.** Custom `--run` and `--cmd` runners require `--max-call-cost-usd USD` under positive `--budget-usd`, and custom `--generate` callbacks require `--max-generate-cost-usd USD`.
