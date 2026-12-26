# GateAdapt

CI for agent changes. GateAdapt runs paired statistical tests on prompt, model, scaffold, and harness changes and returns one of four verdicts (`COMMIT`, `REJECT`, `ABSTAIN`, or `SCOPE_CORRECT`).

Whole-suite pass-rate diffs are noisy. On a 24-task panel, single-trial pass rates can swing 8 to 17 percentage points with no code change. GateAdapt measures both arms on the same tasks, computes exact p-values and level-matched confidence intervals, enforces cost, latency, and safety limits, and writes every decision to an append-only `ledger.jsonl`. It requires Python 3.10+ and PyYAML.

- `COMMIT`. The change passes its statistical test, holds on fresh probe items, and clears all guardrails.
- `REJECT`. The change harms performance, breaches a guardrail, leaks held-out IDs, or fails the transfer probe.
- `ABSTAIN`. The evidence is too thin to decide. The CLI exits `3` and reports how many more tasks are needed.
- `SCOPE_CORRECT`. The gain is real only inside a subregion. The gate narrows the admitted scope to that subregion.

## Install

```bash
pip install gateadapt            # CLI and Python library
pip install -e ".[dev]"          # development install (pytest)
```

## Quickstart

Start with pre-recorded eval logs from your existing runner, drop the Action into a PR workflow, or run the bundled toy harness locally.

### Compare two eval runs

`gateadapt compare` reads Inspect AI (`.eval` or `.json`), promptfoo (JSON or JSONL), Harbor (job directories or `result.json`), CTRF (`pytest-ctrf`), JSONL, and CSV files.

```bash
# Multi-trial superiority check (task-clustered exact sign-flip plus pass@3 and pass^3)
gateadapt compare jobs/base jobs/candidate --pass-k 3

# Model-swap non-inferiority with cost, tail-latency, and safety guardrails
gateadapt compare prod.eval cheaper_model.eval \
    --mode non-inferior --margin 0.02 \
    --max-cost 0.005 --max-p95-latency-ms 400 \
    --zero-tolerance pii_leak
```

### Run in GitHub Actions

The bundled composite Action posts and updates one PR comment, writes `$GITHUB_STEP_SUMMARY`, and can write JUnit XML.

```yaml
permissions:
  contents: read
  pull-requests: write

jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: ./run_evals.sh   # writes base.eval and cand.eval (or jsonl/csv/promptfoo/harbor)
      - uses: taneemishere/gateadapt-library@v0.8.1
        with:
          mode: compare
          baseline: base.eval
          candidate: cand.eval
          junit-path: gateadapt-junit.xml
          fail-on-abstain: "false"
```

### Try the bundled toy harness

No API key or compute is needed for the local demo.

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

We ran 288 live episodes (24 tasks, 3 trials per task, 4 arms) on Terminal-Bench 2.0 through Harbor `0.31.0` and NVIDIA NIM. All lightweight trial files are committed so the comparisons replay offline in under two seconds. See the [Terminal-Bench 2.0 write-up](https://github.com/taneemishere/gateadapt-library/blob/main/benchmarks/terminal-bench/README.md) for the scripts and raw numbers.

| PR scenario | Naive pass-rate gate | `gateadapt==0.8.0` verdict (exit) | Evidence |
|---|---|---|---|
| No-op prompt tweak (PR 1) | Ships +8.3pp (+16.7pp on 1 trial) or blocks on noise | `ABSTAIN` (`3`) | `diff = +/-8.3pp`, exact sign-flip `p = 0.3149`, CI `[-22.2pp, +6.7pp]` |
| Cheaper/faster swap, -59.8% cost, -25.5% p95 (PR 2) | Cost-only approval ships a -26.4pp drop | `ABSTAIN` (`3`) under NI `--margin 0.03` | `diff = -26.4pp` (45.8% to 19.4%), `p = 1.0` |
| Scaffold fix, 34 to 5 timeouts (PR 3) | Single-trial variance shows only +4.2pp on trial 0 | `COMMIT` (`0`), or `REJECT` (`1`) at `--max-cost 0.06` | `diff = +18.1pp`, `p = 0.0391`, `pass@3` 62.5% to 75.0%, p95 -47.9% |
| 3 concurrent PRs in one family, `wealth=0.09` (PR 4) | Separate CI jobs spend past the family budget | `ledger merge` refuses `#103` (`1`) | `#101` and `#102` exhaust family alpha; provisional `#103` is refused at merge |

## Features in v0.8

- **Multi-trial task-clustered tests (`--trials k`, `--pass-k K`).** The task stays the paired unit (`n = len(tasks)`). Multi-trial superiority uses an exact sign-flip permutation test; multi-trial non-inferiority uses Maurer-Pontil empirical Bernstein. Power hints count tasks, and unbiased `pass@k` and `pass^k` are reported as informational numbers.
- **Offline adapters and external commands (`compare`, `--cmd`).** Reads Inspect AI, promptfoo, Harbor, CTRF, JSONL, and CSV logs directly, or drives non-Python agents over stdin/stdout JSON.
- **Non-inferiority and guardrails.** Supports `--mode non-inferior --margin M` with paired `--max-cost`, `--max-p95-latency-ms`, percentage increase caps, and `--zero-tolerance` safety rules.
- **Pre-dispatch spend cap (`--budget-usd`).** Reserves a conservative cost bound per call across `--workers N`, supports token pricing on `ChatClient` and explicit ceilings (`--max-call-cost-usd`) for custom runners, flushes completed episodes to `--cache`, and exits `4` on stop so reruns resume without paying twice.
- **Cross-PR read-only ledger (`--ledger-read-only`, `ledger merge`).** PR jobs evaluate against `main`'s ledger snapshot and emit deterministic PR-keyed fragments. `gateadapt ledger merge` replays them in merge order on `main` and refuses fragments whose family alpha no longer fits.
- **Staged lifecycle (`admit`, `sequence`, `audit`, `status`).** Runs schema and leakage checks (G0), paired measurement with transfer probe and scope narrowing (G1), direction-blind fresh synthesis (G2), and pairwise interaction checks, deferred promotion, and drift audits (G3).

## Exit codes

| code | meaning |
|---|---|
| `0` | `commit` or `scope_correct` (and `abstain` with `--abstain-ok`) |
| `1` | `reject`, or a refused fragment in `ledger merge` |
| `2` | bad input (missing file, bad scope, duplicate or mismatched task IDs, invalid telemetry or pricing) |
| `3` | `abstain` (not enough evidence yet) |
| `4` | agent failure (`run()` or `--cmd` error, score outside `[0, 1]`, or `--budget-usd` stop) |

Set `GATEADAPT_DEBUG=1` to print tracebacks on errors.

## Documentation

| Guide | Contents |
|---|---|
| [Quickstart and lifecycle](https://github.com/taneemishere/gateadapt-library/blob/main/docs/quickstart.md) | Toy agent demos, G2 synthesis, G3 promotion and conflict revocation, live LLM runs (`live_agent.py`), `replay`, `power`, `status` |
| [Eval runners and guardrails](https://github.com/taneemishere/gateadapt-library/blob/main/docs/runners-and-guardrails.md) | Inspect AI, promptfoo, Harbor, CTRF, JSONL, and CSV adapters, `--cmd`, `--trials` and `--pass-k`, `--mode non-inferior`, guardrails, `--budget-usd` |
| [CI and cross-PR ledger](https://github.com/taneemishere/gateadapt-library/blob/main/docs/ci-and-ledger.md) | GitHub Action, `--json`, `--markdown`, `--junit`, `--workers N`, PR fragment publishing and `main` merge-order replay |
| [Python API and input schemas](https://github.com/taneemishere/gateadapt-library/blob/main/docs/python-api.md) | `Gate`, `Mutation`, `compare_runs`, `tasks.jsonl`, `mutation.yaml`, Scope DSL, exit code details |
| [Architecture, statistics, and limits](https://github.com/taneemishere/gateadapt-library/blob/main/docs/statistics.md) | Exact McNemar, sign-flip permutation, Maurer-Pontil NI, family alpha pool bound, honesty notes, assumptions and limits |
| [Terminal-Bench 2.0 proof](https://github.com/taneemishere/gateadapt-library/blob/main/benchmarks/terminal-bench/README.md) | 288-episode Harbor and NVIDIA NIM benchmark artifacts and offline replay script |
