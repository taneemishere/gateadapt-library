# GateAdapt

CI for agent changes. GateAdapt runs paired statistical tests on prompt, model, scaffold, and harness changes and returns one of four verdicts (`COMMIT`, `REJECT`, `ABSTAIN`, or `SCOPE_CORRECT`).

Whole-suite pass-rate diffs are noisy. On a 24-task panel, single-trial pass rates can swing 8 to 17 percentage points with no code change. GateAdapt pairs both arms on the same tasks, computes finite-sample p-values and level-matched confidence intervals, enforces cost, latency, and safety guardrails, and optionally logs decisions to an append-only `ledger.jsonl`. It requires Python 3.10+, PyYAML, and `zstandard` (on Python `< 3.14` for Zstandard-compressed Inspect `.eval` archives).

- `COMMIT`. The change passes the configured statistical test, clears all configured guardrails, and passes the optional transfer probe when supplied.
- `REJECT`. The change harms performance, breaches a guardrail, fails a G0 check (such as explicit dev-ID references in mutation content or an unknown scope feature), or fails the transfer probe.
- `ABSTAIN` (CLI/JSON `abstain_with_record`). The evidence is too thin to decide. The CLI exits `3`, shows how much more evidence is needed when measurable, and flags infeasible non-inferiority margins.
- `SCOPE_CORRECT`. In superiority mode, the gain is real only inside a subregion, so the gate narrows the admitted scope to that subregion.

## Install

```bash
pip install gateadapt            # CLI and Python library
pip install -e ".[dev]"          # development install (pytest)
```

## Quickstart

Start by comparing two pre-recorded runs from your existing eval runner, drop the composite Action into a PR workflow, or run the bundled local toy harness.

### Compare two eval runs

Keep your existing runner and generate both a trusted baseline run and a candidate run on the same tasks. A bare `gateadapt compare` runs the paired statistical test and any configured guardrails. Pass paired, ID-disjoint `--probe-base`/`--probe-cand` or `--reserve-base`/`--reserve-cand` files to add a transfer probe or G2 reserve pool, and `--ledger ledger.jsonl` to persist verdicts and family alpha budgets.

Expected quality failures from a test runner (such as `pytest` exit `1`) should still write their report so `gateadapt compare` can evaluate the pair. Keep genuine runner crashes (missing config, import failure, no tests collected) as job failures.

**Inspect AI** (native `.eval` Zstandard/Deflate archives or `--log-format json`; add `--scorer name` or `name.key` for multi-scorer logs; native token usage does not populate `cost_usd`, so supply `metadata.cost_usd` on every trial when using `--max-cost`)

```bash
inspect eval eval.py --model openai/gpt-4o-mini --log-format json --log-dir logs/base
inspect eval eval.py --model openai/gpt-4o      --log-format json --log-dir logs/cand
gateadapt compare logs/base/*.json logs/cand/*.json --format inspect
```

**promptfoo** (export one prompt/provider per file; add stable `metadata: {id: ...}` on each test before editing, reordering, or exporting JSONL repeats; JSON `--repeat` exports group iterations per task instead of inflating `n`)

```bash
promptfoo eval -c base.yaml --repeat 3 -o base.json
promptfoo eval -c cand.yaml --repeat 3 -o cand.json
gateadapt compare base.json cand.json --format promptfoo --pass-k 3
```

**Harbor** (keep per-trial job directories for scores and telemetry; job-level summary `result.json` works for scores only)

```bash
gateadapt compare jobs/base jobs/candidate --format harbor --pass-k 3
```

**pytest (native JUnit XML or CTRF)** (zero extra dependencies with `--junitxml`; repeated testcases require `--trials`; add `--junit-time-as-latency` to opt in to mapping `time` to `latency_ms`)

```bash
AGENT_CONFIG=configs/base.yaml pytest --junitxml=base.xml || [ $? -eq 1 ]
AGENT_CONFIG=configs/cand.yaml pytest --junitxml=cand.xml || [ $? -eq 1 ]
gateadapt compare base.xml cand.xml --format junit
```

**Non-inferiority and guardrails** (requires complete finite nonnegative `cost_usd` and `latency_ms` on every trial in both arms when capped)

```bash
gateadapt compare base.jsonl cand.jsonl \
    --mode non-inferior --margin 0.02 \
    --max-cost 0.005 --max-p95-latency-ms 400 \
    --zero-tolerance pii_leak
```

**Multi-metric gating** (conjunctive IUT runs every metric at full `α` with no Bonferroni; pass `--metric-policy holm` for simultaneous-win / hybrid superiority + NI, where Holm divides only by the superiority count `S`)

```bash
gateadapt compare base.eval cand.eval \
    --metric accuracy:superiority \
    --metric faithfulness:non-inferior:0.03
```

### Run in GitHub Actions

The bundled composite Action compares existing artifacts produced by your eval step (or a pinned baseline downloaded from CI artifacts), posts and updates one sticky PR comment, writes `$GITHUB_STEP_SUMMARY`, and can emit JUnit XML (`junit-path` is an output path; add `actions/upload-artifact` if you want to keep it).

```yaml
name: Eval Gate
on:
  pull_request:

permissions:
  contents: read
  pull-requests: write

jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/checkout@v4
        with:
          ref: ${{ github.event.pull_request.base.sha }}
          path: base-ref
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Generate baseline and candidate reports
        run: |
          pip install -r requirements-eval.txt
          # Run the same test suite on the PR base and head; allow expected
          # test-failure exit 1 while preserving crashes.
          (cd base-ref && { pytest tests --ctrf ../base.json || [ $? -eq 1 ]; })
          pytest tests --ctrf cand.json || [ $? -eq 1 ]
      - uses: taneemishere/gateadapt-library@v0.12.0
        with:
          mode: compare
          format: ctrf
          baseline: base.json
          candidate: cand.json
          junit-path: gateadapt-junit.xml
          fail-on-abstain: "false"
```

### Try the bundled toy harness

Run `gateadapt init` once in an empty directory (skip it in a clone of this repo). No API key is needed.

```bash
gateadapt init
gateadapt admit examples/mutations/refusal_contract.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl \
    --reserve examples/tasks_reserve.jsonl \
    --run examples/toy_agent.py:run
```

## Terminal-Bench 2.0 benchmark

We ran 288 live episodes (24 tasks, 3 trials per task, 4 arms) on Terminal-Bench 2.0 through Harbor `0.31.0` and NVIDIA NIM, originally gated with `gateadapt==0.8.0` and verified offline on `0.8.2`. All lightweight trial files are committed so every comparison replays offline in a few seconds. See the [Terminal-Bench 2.0 write-up](https://github.com/taneemishere/gateadapt-library/blob/main/benchmarks/terminal-bench/README.md) for the scripts, scope caveats, `$0` timeout telemetry notes, and raw numbers.

| PR scenario | Naive pass-rate gate | GateAdapt verdict (exit) | Evidence |
|---|---|---|---|
| No-op prompt tweak (PR 1) | Ships +8.3pp (+16.7pp on 1 trial) or blocks on noise | `ABSTAIN` (`3`) | `p = 0.3149`; forward `-8.3pp` (`[-22.2pp, +6.7pp]`), reversed `+8.3pp` (`[-6.7pp, +22.2pp]`) |
| Cheaper/faster swap, -59.8% ref cost, -25.5% p95 (PR 2) | Cost-only approval ships a -26.4pp drop | `ABSTAIN` (`3`) under NI `--margin 0.03` | `diff = -26.4pp` (45.8% to 19.4%), `p = 1.0`, betting 95% CI `[-53.1pp, +1.3pp]`; zero-diff NI at `0.03` needs `n >= 169` |
| Scaffold plus `enable_thinking: false` under 360s timeout, 34 to 5 timeouts (PR 3) | Single-trial variance shows only +4.2pp on trial 0 | `COMMIT` (`0`), or `REJECT` (`1`) at `--max-cost 0.06` | `diff = +18.1pp`, `p = 0.0391`, `pass@3` 62.5% to 75.0%, p95 -47.9% |
| 3 concurrent PRs in one family, `wealth=0.09` (PR 4) | Separate CI jobs spend past the family budget | `ledger merge` refuses `#103` (`1`) | `#101` and `#102` exhaust family alpha; provisional `#103` is refused at merge |

## Exit codes

| code | meaning |
|---|---|
| `0` | `commit` or `scope_correct` (and `abstain` with `--abstain-ok`) |
| `1` | `reject` (including G0 rejections such as unknown scope features), `audit` revocation, or a refused fragment in `ledger merge` |
| `2` | handled input error (missing file, malformed scope syntax, duplicate or mismatched task IDs, invalid telemetry or pricing) |
| `3` | `abstain` (`abstain_with_record`, not enough evidence yet) |
| `4` | handled execution error (`run()` or `--cmd` error, import failure in an existing runner, score outside `[0, 1]`, or `--budget-usd` stop) |

Unexpected exceptions are not guaranteed to follow this table. Setting `GATEADAPT_DEBUG` to any non-empty value re-raises tracebacks and alters normal exit handling.

## Documentation

| Guide | Contents |
|---|---|
| [Quickstart and lifecycle](https://github.com/taneemishere/gateadapt-library/blob/main/docs/quickstart.md) | Local toy agent demos, G2 synthesis, G3 promotion and conflict revocation, live LLM runs (`live_agent.py`), `replay`, `power`, `status` |
| [Eval runners and guardrails](https://github.com/taneemishere/gateadapt-library/blob/main/docs/runners-and-guardrails.md) | Inspect AI, promptfoo, Harbor, CTRF, JSONL, and CSV adapters, `--cmd`, `--trials` and `--pass-k`, `--mode non-inferior`, guardrails, `--budget-usd` |
| [CI and cross-PR ledger](https://github.com/taneemishere/gateadapt-library/blob/main/docs/ci-and-ledger.md) | GitHub Action, `--json`, `--markdown`, `--junit`, `--workers N`, PR fragment publishing and `main` merge-order replay |
| [Python API and input schemas](https://github.com/taneemishere/gateadapt-library/blob/main/docs/python-api.md) | `Gate`, `Mutation`, `compare_runs`, `tasks.jsonl`, `mutation.yaml`, Scope DSL, exit code details |
| [Architecture, statistics, and limits](https://github.com/taneemishere/gateadapt-library/blob/main/docs/statistics.md) | Exact McNemar, sign-flip permutation, betting martingale NI, `AlphaPool` / `SAFFRON` / `ADDIS` online FDR, honesty notes, assumptions and limits |
| [Terminal-Bench 2.0 proof](https://github.com/taneemishere/gateadapt-library/blob/main/benchmarks/terminal-bench/README.md) | 288-episode Harbor and NVIDIA NIM benchmark artifacts and offline replay script |
