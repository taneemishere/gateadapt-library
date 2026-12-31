# Online FDR (`SAFFRON`) vs `AlphaPool` vs Naive PR-Stream Benchmark

Reproducible, zero-API-cost simulation comparing GateAdapt's two multiplicity policies (`alpha_pool` and `saffron`) against an uncorrected (`naive`) per-PR gate over long-running pull-request streams.

## Reproduce

```bash
python benchmarks/online-fdr/run_benchmark.py
```

Writes `benchmarks/online-fdr/results/summary.json`.

## Setup

- `200` Monte Carlo streams of `60` PRs each in a single mutation family (`n = 60` paired binary tasks per PR, `alpha = 0.05`).
- `10%` true-improvement PRs (`6` per stream, true paired lift `+0.30` from `base = 0.40`) and `90%` null PRs (`54` per stream, exchangeable arms).
- Exact McNemar sign test (`sign_test_p`) on every PR.
- Two regimes:
  1. **Independent PRs (`corr_weight = 0.0`):** fresh independent paired task draws per PR (where SAFFRON's theoretical online FDR guarantee holds).
  2. **Correlated PRs (`corr_weight = 0.8`):** all `60` PRs share one frozen baseline panel and a strongly correlated task-level latent noise component (violating SAFFRON's independence assumption, as happens when a long PR stream hits one static `dev` deck).

## Results (`results/summary.json`)

### Independent PRs (`corr_weight = 0.0`)

| Policy | Empirical FDR | Empirical FWER | Power | Mean true commits | Mean false commits | PRs blocked by budget |
|---|---:|---:|---:|---:|---:|---:|
| Naive (uncorrected `α = 0.05`) | `0.1113` | `0.5350` | `0.8850` | `5.31` | `0.765` | `0.0%` |
| `AlphaPool` (`wealth = 0.10, looks = 2`) | `0.0325` | `0.0400` | `0.0342` | `0.20` | `0.040` | `96.2%` |
| `SAFFRON` (`α = 0.05, τ = 1.0, λ = 0.5`) | `0.0029` | `0.0150` | `0.2783` | `1.67` | `0.015` | `0.0%` |

### Correlated PRs on a shared frozen `dev` panel (`corr_weight = 0.8`)

| Policy | Empirical FDR | Empirical FWER | Power | Mean true commits | Mean false commits | PRs blocked by budget |
|---|---:|---:|---:|---:|---:|---:|
| Naive (uncorrected `α = 0.05`) | `0.0509` | `0.1400` | `0.8817` | `5.29` | `0.765` | `0.0%` |
| `AlphaPool` (`wealth = 0.10, looks = 2`) | `0.0200` | `0.0200` | `0.0233` | `0.14` | `0.030` | `96.4%` |
| `SAFFRON` (`α = 0.05, τ = 1.0, λ = 0.5`) | `0.0188` | `0.0600` | `0.2742` | `1.65` | `0.295` | `0.0%` |

## Takeaways

1. **`AlphaPool` stalling is the cost of a stricter guarantee.** `AlphaPool` enforces a family-wise / expected false-discovery cap (`E[D] <= looks * alpha / (1 - alpha)`), which is strictly stronger than FDR. Holding FWER at `0.04` (independent) and `0.02` (correlated) requires stopping the family once unresolved looks exhaust the fixed wealth (`96.2%` of PRs blocked in a 60-PR stream).
2. **`SAFFRON` keeps long PR streams moving under independence.** On independent PRs, `SAFFRON` never stalls (`0.0%` blocked), achieves **8.1× higher power** than `AlphaPool` (`0.2783` vs `0.0342`), and keeps empirical FDR at `0.0029` (well below `0.05`, vs `0.1113` for Naive).
3. **Dependence matters.** `SAFFRON`'s theoretical FDR guarantee assumes independent (or conditionally super-uniform) p-values across steps. Under strong shared-panel correlation (`corr_weight = 0.8`), false commits cluster on unlucky `dev` draws — `SAFFRON`'s mean false commits jump from `0.015` to `0.295` and FWER rises from `0.015` to `0.060` (while empirical FDR stays `0.0188` here). Refreshing or rotating evaluation panels (or using frozen `probe` / `audit` decks) remains essential for long-running shared-panel CI streams.
