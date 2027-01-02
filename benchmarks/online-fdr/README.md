# Online FDR (`SAFFRON` & `e-LOND`) vs `AlphaPool` vs Naive PR-Stream Benchmark

Reproducible, zero-API-cost simulation comparing GateAdapt's multiplicity policies (`alpha_pool`, `saffron`, and `e_lond`) against an uncorrected (`naive`) per-PR gate over long-running pull-request streams — reporting **both empirical FDR and power** at `n = 60` and `n = 24`.

## Reproduce

```bash
python benchmarks/online-fdr/run_benchmark.py
```

Writes `benchmarks/online-fdr/results/summary.json`.

## Setup

- `200` Monte Carlo streams of `60` PRs each in a single mutation family (`n = 60` and `n = 24` paired binary tasks per PR, `alpha = 0.05`).
- `10%` true-improvement PRs (`6` per stream, true paired lift `+0.30` from `base = 0.40`) and `90%` null PRs (`54` per stream, exchangeable arms).
- Exact McNemar sign test (`sign_test_p`) for Naive / `AlphaPool` / `SAFFRON`, and exact canonical-hash-ordered diversified betting e-value (`betting_superiority_e`, $K_n^+(0.5)$) for `e-LOND` (Xu & Ramdas 2024).
- Two dependence regimes at each panel size:
  1. **Independent PRs (`corr_weight = 0.0`):** fresh independent paired task draws per PR (where SAFFRON's theoretical online FDR guarantee holds).
  2. **Correlated PRs (`corr_weight = 0.8`):** all `60` PRs share one frozen baseline panel and a strongly correlated task-level latent noise component (violating SAFFRON's independence assumption, as happens when a long PR stream hits one static `dev` deck).

## Results (`results/summary.json`)

### Independent PRs (`n = 60, corr_weight = 0.0`)

| Policy | Empirical FDR | Empirical FWER | Power | Mean true commits | Mean false commits | PRs blocked by budget |
|---|---:|---:|---:|---:|---:|---:|
| Naive (uncorrected `α = 0.05`) | `0.1113` | `0.5350` | `0.8850` | `5.31` | `0.765` | `0.0%` |
| `AlphaPool` (`wealth = 0.10, looks = 2`) | `0.0325` | `0.0400` | `0.0342` | `0.20` | `0.040` | `96.2%` |
| `SAFFRON` (`α = 0.05, τ = 1.0, λ = 0.5`) | `0.0029` | `0.0150` | `0.2783` | `1.67` | `0.015` | `0.0%` |
| `e-LOND` (`α = 0.05`, betting e-values) | `0.0000` | `0.0000` | `0.1233` | `0.74` | `0.000` | `0.0%` |

### Correlated PRs on a shared frozen `dev` panel (`n = 60, corr_weight = 0.8`)

| Policy | Empirical FDR | Empirical FWER | Power | Mean true commits | Mean false commits | PRs blocked by budget |
|---|---:|---:|---:|---:|---:|---:|
| Naive (uncorrected `α = 0.05`) | `0.0509` | `0.1400` | `0.8817` | `5.29` | `0.765` | `0.0%` |
| `AlphaPool` (`wealth = 0.10, looks = 2`) | `0.0200` | `0.0200` | `0.0233` | `0.14` | `0.030` | `96.4%` |
| `SAFFRON` (`α = 0.05, τ = 1.0, λ = 0.5`) | `0.0188` | `0.0600` | `0.2742` | `1.65` | `0.295` | `0.0%` |
| `e-LOND` (`α = 0.05`, betting e-values) | `0.0000` | `0.0000` | `0.1150` | `0.69` | `0.000` | `0.0%` |

### Small-panel power reality check (`n = 24`)

| Regime & Policy | Empirical FDR | Empirical FWER | Power | Mean true commits | Mean false commits |
|---|---:|---:|---:|---:|---:|
| `n = 24` Independent — Naive | `0.1810` | `0.4650` | `0.4367` | `2.62` | `0.655` |
| `n = 24` Independent — `AlphaPool` | `0.0200` | `0.0200` | `0.0192` | `0.12` | `0.020` |
| `n = 24` Independent — `SAFFRON` | `0.0000` | `0.0000` | `0.0125` | `0.07` | `0.000` |
| `n = 24` Independent — `e-LOND` | `0.0000` | `0.0000` | `0.0092` | `0.06` | `0.000` |
| `n = 24` Correlated (`0.8`) — Naive | `0.0430` | `0.1150` | `0.4500` | `2.70` | `0.585` |
| `n = 24` Correlated (`0.8`) — `AlphaPool` | `0.0100` | `0.0100` | `0.0133` | `0.08` | `0.020` |
| `n = 24` Correlated (`0.8`) — `SAFFRON` | `0.0078` | `0.0200` | `0.0233` | `0.14` | `0.135` |
| `n = 24` Correlated (`0.8`) — `e-LOND` | `0.0033` | `0.0050` | `0.0042` | `0.03` | `0.010` |

## Takeaways

1. **`AlphaPool` stalling is the cost of a stricter guarantee.** `AlphaPool` enforces a family-wise / expected false-discovery cap (`E[D] <= looks * alpha / (1 - alpha)`), which requires stopping the family once unresolved looks exhaust the fixed wealth (`96.2%` of PRs blocked in a 60-PR stream).
2. **`SAFFRON` keeps long PR streams moving under independence.** On independent `n = 60` PRs, `SAFFRON` never stalls (`0.0%` blocked), achieves **8.1× higher power** than `AlphaPool` (`0.2783` vs `0.0342`), and keeps empirical FDR at `0.0029` (vs `0.1113` for Naive).
3. **`e-LOND` protects shared-panel PR streams under arbitrary dependence.** Under `corr_weight = 0.8`, `SAFFRON`'s mean false commits jump **19.7×** (`0.015` → `0.295`) and FWER rises to `0.060`. `e-LOND` holds empirical FDR at `0.0000` (`0.000` false commits) with `0.0%` PRs blocked and **4.9× higher power** than `AlphaPool` (`0.1150` vs `0.0233`), trading off ~`2.4×` power vs `SAFFRON` for arbitrary-dependence validity.
4. **Honest small-panel power (`n = 24`).** At `n = 24`, betting e-values are substantially weaker than fixed-$n$ p-values, and both `SAFFRON` (`1.25%`–`2.33%` power) and `e-LOND` (`0.42%`–`0.92%` power) rarely commit on `+0.30` wins. Online FDR requires adequately sized panels (`n >= 60`) or larger effects to commit reliably.
