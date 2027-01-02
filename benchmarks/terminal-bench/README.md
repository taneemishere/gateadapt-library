# Terminal-Bench 2.0 benchmark with GateAdapt

This directory contains a public benchmark comparing naive pass-rate gating against GateAdapt on Terminal-Bench 2.0 (`laude-institute/terminal-bench-2`), run through Harbor (`harbor==0.31.0`) with the `terminus-2` agent on NVIDIA NIM (`$NVIDIA_API_KEY`). The live Harbor episodes were originally gated with `gateadapt==0.8.0`, and every offline comparison below replays cleanly on `gateadapt==0.8.2` with the same verdicts plus non-inferiority feasibility hints.

All 288 lightweight trial files (`result.json` plus summary JSONL, zero rate-limit failures, no container logs) and comparison outputs (`results/comparisons.json`) are committed here, so every `gateadapt` verdict replays offline in a few seconds.

Scope note. These artifacts cover one model family (Nemotron 3.5), one hosted provider (NVIDIA NIM), 24 CPU-only easy and fast medium tasks, and one live run. They demonstrate concrete gating behavior on real agent trajectories, not general error rates across arbitrary models or benchmarks.

## 1. Benchmark setup

| Parameter | Value |
|---|---|
| Benchmark | `terminal-bench@2.0` (24 CPU-only `easy` and fast `medium` tasks in `tasks_24.txt`) |
| Trials per task | `k = 3` (72 episodes per arm, 288 episodes across 4 arms) |
| Agent and runner | `harbor==0.31.0`, `terminus-2`, `max_turns=20`, `temperature=0.2`, `agent_timeout_multiplier=0.4` (360s on 900s default tasks) |
| Baseline model | `nvidia/nemotron-3.5-super-vl-120b-a12b` (NVIDIA NIM OpenAI-compatible API) |
| Swap model (`pr2`) | `nvidia/nemotron-3.5-lightning-30b-a3b` (NVIDIA NIM) |
| GateAdapt version | Live benchmark originally gated with `gateadapt==0.8.0`; offline replay verified on `gateadapt==0.8.2` (`gateadapt compare <base> <cand> --pass-k 3`, `gateadapt ledger merge`) |
| Token-priced `cost_usd` | NVIDIA NIM does not return `cost_usd`. `export_arm.py` applies reference rates of `$0.60` input / `$2.40` output per 1M tokens for Super and `$0.15` input / `$0.60` output per 1M tokens for Lightning. |

**Important cost and timeout caveats.**

- `pr3` combines a structured prompt scaffold (`prompts/pr3_scaffold.txt`) with `enable_thinking: false` under the tight `0.4x` (360s) agent timeout multiplier. Most of the pass-rate lift comes from eliminating timeouts (34 down to 5) under that 360s ceiling, not from a pure prompt-quality change alone.
- Some timed-out episodes logged zero tokens and therefore `$0` reference cost in `export_arm.py` (`base` had 5 of 72, `pr1` had 7 of 72, `pr2` had 4 of 72, and `pr3` had 0 of 72). Those `$0` timeout rows pull `base`'s mean reference cost down and make `pr3`'s relative cost increase (`+36.1%`) look larger than actual billed token spend on non-timeout episodes. Treat the `--max-cost 0.06` check below as a guardrail demonstration on the exported telemetry, not as an invoice comparison.

## 2. Arm summary (24 tasks, 3 trials, 72 episodes per arm)

| Arm | Description | Pass rate | `pass@3` | `pass^3` | `AgentTimeoutError` | `$0` / 0-token timeouts | Mean duration | GateAdapt p95 latency | Mean `cost_usd` (ref) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `nemotron-3.5-super-vl-120b-a12b`, default prompt | 33/72 (45.8%) | 62.5% | 33.3% | 34 | 5 | 310.9s | 644.3s | $0.0521 |
| `pr1` | No-op cosmetic prompt tweak (`prompts/pr1_noop.txt`) | 27/72 (37.5%) | 58.3% | 16.7% | 37 | 7 | 325.6s | 638.6s | $0.0467 (-10.3%) |
| `pr2` | Cheaper/faster NIM swap (`nemotron-3.5-lightning-30b-a3b`) | 14/72 (19.4%) | 33.3% | 8.3% | 26 | 4 | 289.4s | 480.0s (-25.5%) | $0.0210 (-59.8%) |
| `pr3` | Structured scaffold (`prompts/pr3_scaffold.txt`) plus `enable_thinking: false` | 46/72 (63.9%) | 75.0% | 50.0% | 5 | 0 | 169.0s | 336.0s (-47.9%) | $0.0709 (+36.1%) |

Single-trial (`k = 1`) pass rates across the 24 tasks move around on an unchanged arm.

- **`base`.** Trial 0 = 12/24 (50.0%), trial 1 = 10/24 (41.7%), trial 2 = 11/24 (45.8%). That is an 8.3pp swing with no code changes.
- **`pr1`.** Trial 0 = 9/24 (37.5%), trial 1 = 8/24 (33.3%), trial 2 = 10/24 (41.7%), another 8.3pp swing.
- **`pr2`.** Trial 0 = 5/24 (20.8%), trial 1 = 6/24 (25.0%), trial 2 = 3/24 (12.5%).
- **`pr3`.** Trial 0 = 13/24 (54.2%), trial 1 = 17/24 (70.8%), trial 2 = 16/24 (66.7%).

## 3. Naive gating vs. GateAdapt across 4 PR scenarios

| Scenario | Change | Naive pass-rate gate | GateAdapt verdict (exit) | Statistics and guardrails |
|---|---|---|---|---|
| PR 1 | No-op cosmetic prompt tweak (`base` to `pr1`, and reversed `pr1` to `base`) | Ships a false positive on `pr1[1]` to `base[0]` (+16.7pp on 1 trial, +8.3pp across 3 trials) or blocks on -8.3pp noise | `ABSTAIN` (`3`) in both directions | Exact sign-flip `p = 0.3149`; forward `-8.3pp`, 95% CI `[-22.2pp, +6.7pp]` (4 wins, 8 losses); reversed `+8.3pp`, 95% CI `[-6.7pp, +22.2pp]` (8 wins, 4 losses) |
| PR 2 | Cheaper/faster NIM model swap (`lightning-30b`, -59.8% cost, -25.5% p95 latency) | Cost-only approval ships a -26.4pp drop; naive non-regression blocks with no CI | `ABSTAIN` (`3`) under `--mode non-inferior --margin 0.03` | `diff = -26.4pp`, `p = 1.0` (1 win vs 12 losses); see finite-sample NI limit below |
| PR 3 | Scaffold plus `enable_thinking: false` under 360s timeout (cuts `AgentTimeoutError` from 34 to 5) | Single-trial `trial 0` shows only +4.2pp (12 to 13/24), easy to miss or mis-threshold | `COMMIT` (`0`) with `--pass-k 3`; `REJECT` (`1`) when `--max-cost 0.06` is set | `diff = +18.1pp`, exact sign-flip `p = 0.0391`, 95% CI `[+3.0pp, +33.3pp]` (7 wins vs 1 loss), `pass@3` 62.5% to 75.0%, `pass^3` 33.3% to 50.0%, p95 latency -47.9% |
| PR 4 | 3 concurrent PRs (`#101`, `#102`, `#103`) in shared `--family prompt-tuning --wealth 0.09 --looks 1` | Separate CI jobs have no shared alpha budget, so `#103` merges after `#101` and `#102` | `gateadapt ledger merge` refuses `#103` (`1`) | `#101` and `#102` each spend `0.045` (`0.090` total). Provisional `#103` (`COMMIT` at `p = 0.0391 < 0.045`) is refused with `family_budget_exhausted` (`remaining: 0.0, needed: 0.045`) |

## 4. Finite-sample non-inferiority bounds (`n = 24`)

GateAdapt uses a Waudby-Smith & Ramdas (2024) diversified betting martingale for multi-trial clustered (`k > 1`) and mixed per-item binary (`k = 1`, `w > 0, l > 0`) non-inferiority, plus exact Clopper-Pearson on zero-win/zero-loss binary panels (falling back to boundary-guarded Tango only for aggregate-count inputs without per-item rows). Both the betting and Clopper-Pearson bounds are finite-sample valid; the aggregate-only Tango fallback is a score approximation.

- At `n = 24, k = 3` under the gate's 95% two-sided interval (one-sided `alpha / 2 = 0.025`), the betting martingale's zero-difference, zero-variance minimum certifiable margin is `0.1914` (`0.0974` at `n = 50`) — **4.64× tighter** than Maurer-Pontil empirical Bernstein (`0.8891` at `n = 24`, `0.4173` at `n = 50`). Certifying a 3% (`0.03`) margin at zero variance requires `n >= 169` tasks (vs. `683` under Maurer-Pontil). On `pr3` (`+18.1pp`, 7 wins vs 1 loss at `n = 24, k = 3`), the betting martingale tightens the 95% NI interval from `[-0.9355, +1.0000]` (`p = 0.6884`) to `[-0.0791, +0.4689]` (`p = 0.0721`), still honestly abstaining at `--margin 0.03` because `n = 24` cannot rule out a `-7.9pp` drop without parametric assumptions. GateAdapt prints an `infeasible margin` explanation on `ABSTAIN` with the exact minimum certifiable margin at `n` and minimum `n` for the requested margin.
- At `n = 24, k = 1` (single-trial binary), the zero-difference minimum margin at the 95% interval (`alpha / 2 = 0.025`) is `0.1425` (requiring `n >= 122` for a 3% margin at zero diff), and smaller when candidate wins exceed losses. On the `trial 1` slice of `base` vs `pr3`, `gateadapt compare --mode non-inferior --margin 0.03 --max-p95-latency-ms 400000` returns `COMMIT` (`exit 0`, `diff = +29.2pp`, `p = 0.0112`, p95 latency `-47.9%`).
- On `pr2` (`nemotron-3.5-lightning-30b-a3b`), the runs showed a -26.4pp drop in pass rate (45.8% to 19.4%, 1 win vs 12 losses; betting 95% CI `[-0.5309, +0.0128]`) alongside a 59.8% reduction in reference cost and 25.5% reduction in p95 latency. That arm fails non-inferiority at any realistic margin, independent of `n`.

## 5. Reproducing

All comparison verdicts replay offline from the committed files, or you can re-run the live Harbor arms against NVIDIA NIM.

### Offline replay (a few seconds, no API key or Docker)

```bash
python benchmarks/terminal-bench/run_comparisons.py
```

This runs every `gateadapt compare` and `gateadapt ledger merge` command against `results/{base,pr1,pr2,pr3}` and regenerates `results/comparisons.json` and `results/ledger_demo/`.

### Full live run on NVIDIA NIM

```bash
export NVIDIA_API_KEY=...
git clone --depth 1 https://github.com/laude-institute/terminal-bench-2.git /tmp/tb2-tasks
python benchmarks/terminal-bench/prebuild_images.py

python benchmarks/terminal-bench/run_arm.py base -k 3 -n 2 --max-turns 20 --agent-timeout-multiplier 0.4 --max-retries 5
python benchmarks/terminal-bench/run_arm.py pr1  -k 3 -n 2 --max-turns 20 --agent-timeout-multiplier 0.4 --max-retries 5
python benchmarks/terminal-bench/run_arm.py pr2  -k 3 -n 3 --max-turns 20 --agent-timeout-multiplier 0.4 --max-retries 5
python benchmarks/terminal-bench/run_arm.py pr3  -k 3 -n 1 --max-turns 20 --agent-timeout-multiplier 0.4 --max-retries 5
python benchmarks/terminal-bench/run_comparisons.py
```
