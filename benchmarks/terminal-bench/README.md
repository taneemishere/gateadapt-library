# Terminal-Bench 2.0 Proof: Naive Pass-Rate Thresholds vs. `gateadapt==0.8.0`

Reproducible public benchmark comparing naive pass-rate gating against **`gateadapt==0.8.0`** on **Terminal-Bench 2.0** (`laude-institute/terminal-bench-2`) executed through **Harbor (`harbor==0.31.0`)** with the `terminus-2` agent on **NVIDIA NIM** (`$NVIDIA_API_KEY`).

All 288 lightweight trial artifacts (`result.json` + summary JSONL, zero rate-limit failures, no giant container logs) and machine-verified comparison outputs (`results/comparisons.json`) are committed in this directory so every `gateadapt` verdict below can be reproduced offline in under 2 seconds.

---

## 1. Benchmark Setup

| Parameter | Value |
|---|---|
| Benchmark | `terminal-bench@2.0` (`24` CPU-only `easy` + fast `medium` tasks in `tasks_24.txt`) |
| Trials per task | `k = 3` (`72` episodes per arm, `288` episodes total across 4 arms) |
| Agent & Runner | `harbor==0.31.0`, `terminus-2`, `max_turns=20`, `temperature=0.2`, `agent_timeout_multiplier=0.4` (360s on 900s default tasks) |
| Baseline model | `nvidia/nemotron-3.5-super-vl-120b-a12b` (NVIDIA NIM OpenAI-compatible API) |
| Swap model (`pr2`) | `nvidia/nemotron-3.5-lightning-30b-a3b` (NVIDIA NIM) |
| GateAdapt version | `gateadapt==0.8.0` (`gateadapt compare <base> <cand> --pass-k 3`, `gateadapt ledger merge`) |
| Token-priced `cost_usd` | NVIDIA NIM does not return `cost_usd`; `export_arm.py` applies transparent reference rates: Super `($0.60 in / $2.40 out per 1M)`, Lightning `($0.15 in / $0.60 out per 1M)` |

---

## 2. Arm Summary (24 Tasks × 3 Trials = 72 Episodes / Arm)

| Arm | Description | Pass Rate | `pass@3` | `pass^3` | `AgentTimeoutError` | Mean Duration | GateAdapt p95 Latency | Mean `cost_usd` *(ref)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`base`** | `nemotron-3.5-super-vl-120b-a12b`, default prompt | **33/72 (45.8%)** | 62.5% | 33.3% | 34 | 310.9s | 644.3s | $0.0521 |
| **`pr1`** | No-op cosmetic prompt tweak (`prompts/pr1_noop.txt`) | **27/72 (37.5%)** | 58.3% | 16.7% | 37 | 325.6s | 638.6s | $0.0467 (-10.3%) |
| **`pr2`** | Cheaper/faster NIM swap (`nemotron-3.5-lightning-30b-a3b`) | **14/72 (19.4%)** | 33.3% | 8.3% | 26 | 289.4s | 480.0s (-25.5%) | $0.0210 (-59.8%) |
| **`pr3`** | Structured scaffold (`prompts/pr3_scaffold.txt`) + `enable_thinking: false` | **46/72 (63.9%)** | 75.0% | 50.0% | 5 | 169.0s | 336.0s (-47.9%) | $0.0709 (+36.1%) |

Per-trial (`k=1`) pass-rate variance across the 24 tasks illustrates why single-trial pass-rate gates misfire:

- `base`: trial 0 = **12/24 (50.0%)**, trial 1 = **10/24 (41.7%)**, trial 2 = **11/24 (45.8%)** — an **8.3pp** swing with zero code changes.
- `pr1`: trial 0 = **9/24 (37.5%)**, trial 1 = **8/24 (33.3%)**, trial 2 = **10/24 (41.7%)** — another **8.3pp** swing.
- `pr2`: trial 0 = **5/24 (20.8%)**, trial 1 = **6/24 (25.0%)**, trial 2 = **3/24 (12.5%)**.
- `pr3`: trial 0 = **13/24 (54.2%)**, trial 1 = **17/24 (70.8%)**, trial 2 = **16/24 (66.7%)**.

---

## 3. Naive Gating vs. `gateadapt==0.8.0` Across 4 PR Scenarios

| Scenario | Change | Naive Pass-Rate Gate | `gateadapt==0.8.0` Verdict (Exit) | Key Statistics & Guardrails |
|---|---|---|---|---|
| **PR 1** | No-op cosmetic prompt tweak (`base → pr1`, and reversed `pr1 → base`) | Ships false positive on `pr1[1] → base[0]` (**+16.7pp** on 1 trial, **+8.3pp** across 3 trials) or blocks on `-8.3pp` noise | **`ABSTAIN` (`3`)** in both directions | `diff = ±8.3pp`, exact sign-flip `p = 0.3149`, 95% CI `[-22.2pp, +6.7pp]` (4 wins vs 8 losses) |
| **PR 2** | Cheaper/faster NIM model swap (`lightning-30b`, `-59.8%` cost, `-25.5%` p95 latency) | Cost-only approval ships a **-26.4pp** regression; naive non-regression blocks without CI | **`ABSTAIN` (`3`)** under `--mode non-inferior --margin 0.03` | `diff = -26.4pp`, `p = 1.0` (1 win vs 12 losses); also see finite-sample note below |
| **PR 3** | Real scaffold + `enable_thinking: false` (fixes 34→5 `AgentTimeoutError` bottleneck) | Single-trial `trial 0` shows only `+4.2pp` (12→13/24), easy to miss or mis-threshold | **`COMMIT` (`0`)** (`--pass-k 3`); **`REJECT` (`1`)** if strict `--max-cost 0.06` is set | `diff = +18.1pp`, exact sign-flip `p = 0.0391`, 95% CI `[+3.0pp, +33.3pp]` (7 wins vs 1 loss), `pass@3: 62.5% → 75.0%`, `pass^3: 33.3% → 50.0%`, p95 latency `-47.9%` |
| **PR 4** | 3 concurrent PRs (`#101`, `#102`, `#103`) in shared `--family prompt-tuning --wealth 0.09 --looks 1` | Independent CI jobs have no shared alpha budget; `#103` merges after `#101` + `#102` | **`gateadapt ledger merge` REFUSES `#103` (`1`)** | `#101` and `#102` each spend `0.045` (`0.090` total); `#103` (provisionally `COMMIT` at `p = 0.0391 < 0.045`) is refused with `family_budget_exhausted` (`remaining: 0.0, needed: 0.045`) |

---

## 4. Finite-Sample Non-Inferiority Note (`n = 24`)

`gateadapt==0.8.0` uses a **Maurer–Pontil empirical Bernstein bound** (`B = 2`) for multi-trial clustered non-inferiority (`k > 1`) and exact Clopper–Pearson / Tango bounds for single-trial binary (`k = 1`):

- At **`n = 24, k = 3`**, the minimum zero-difference margin required for `non_inferiority_p <= 0.05` is **`0.7485`** (`0.5936` at `n = 30`). Consequently, `--mode non-inferior --margin 0.03` on 3-trial `n = 24` **honestly abstains** — even on `pr3` (`+18.1pp`, `p = 1.0`, CI `[-0.931, 1.0]`). Rather than faking precision on 24 tasks, GateAdapt refuses to certify a 3% NI margin until `n` is large enough.
- At **`n = 24, k = 1`** (single-trial binary), the zero-difference minimum margin is **`0.1173`** (tighter when candidate wins exceed losses). On the `trial 1` slice of `base` vs `pr3`, `gateadapt compare --mode non-inferior --margin 0.03 --max-p95-latency-ms 400000` **`COMMIT`s** (`exit 0`, `diff = +29.2pp`, `p = 0.0112`, p95 latency `-47.9%`).
- On **`pr2`** (`nemotron-3.5-lightning-30b-a3b`), the real benchmark data showed a genuine **-26.4pp** quality regression (`45.8% → 19.4%`, 1 win vs 12 losses) despite cutting estimated cost by **-59.8%** and p95 latency by **-25.5%** — so refusing to commit is the right engineering decision regardless of `n`.

---

## 5. Reproducing

### Offline Replay (2 seconds, no API key or Docker required)

```bash
python benchmarks/terminal-bench/run_comparisons.py
```

This runs every `gateadapt compare` and `gateadapt ledger merge` invocation directly against `results/{base,pr1,pr2,pr3}` and regenerates `results/comparisons.json` and `results/ledger_demo/`.

### Full Live Re-Execution on NVIDIA NIM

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
