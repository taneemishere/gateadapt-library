# Multi-Metric Gating: Statistical Theory & Implementation (`v0.11.0`)

Real evaluation suites (Inspect AI, promptfoo, Harbor, JSONL, CSV) routinely record several scores per task—for example `accuracy`, `faithfulness`, and `format` (CTRF reports only carry a single pass/fail test status per case, so CTRF does not support `--scorer` or `--metric`). GateAdapt supports multi-metric gating alongside cost, latency, and zero-tolerance safety guardrails, cleanly separating **conjunctive** gates from **simultaneous-win** and **hybrid** gates.

## 1. Statistical Foundation & Literature

Choosing the right multiplicity rule depends on the composite null hypothesis. Applying Bonferroni across all metrics indiscriminately addresses the wrong error type on conjunctive/guardrail metrics (destroying power), whereas omitting adjustment on disjunctive superiority claims inflates false positives.

### A. Conjunctive Gating: Intersection-Union Test (`metric_policy="iut"`)

Common conjunctive CI policies (`COMMIT` iff **every** configured metric $j \in \{1, \dots, K\}$ passes):

1. **Primary superiority + secondary non-inferiority:**
   - Primary metric $1$: $H_{0,1}: \text{arms exchangeable}$ (or $\Delta_1 \le 0$), rejected when $\hat{\Delta}_1 > 0$ and two-sided $p_1 < \alpha_t$.
   - Secondary metrics $g = 1, \dots, G$: $H_{0,g}: \Delta_g \le -m_g$, rejected when $p_{\text{NI}, g} < \alpha_t / 2$ and $n \ge \text{min\_n}$ (matching the two-sided $(1 - \alpha_t)$ CI lower bound $> -m_g$).
2. **Joint non-inferiority (model / cost / latency swaps):** every metric $g = 1, \dots, G$ must pass non-inferiority.
3. **Co-primary superiority:** every superiority metric $s = 1, \dots, S$ must pass superiority.

In all three cases, the composite null is the **union** $H_0 = \bigcup_{j=1}^K H_{0,j}$ (the candidate fails at least one requirement), and the rejection region is the **intersection** $\bigcap_{j=1}^K R_j$.

By the **Intersection-Union Test (IUT)** theorem (Berger, 1982; Berger & Hsu, 1996; U.S. FDA *Multiple Endpoints in Clinical Trials*, FDA-2016-D-4460, *Co-Primary Endpoints*), if each component test has level $\le \alpha_t$, then for every $\theta \in H_0$ there exists at least one $j^*$ with $\theta \in H_{0, j^*}$, so:

$$P_\theta\!\left(\bigcap_{j=1}^K R_j\right) \le P_\theta(R_{j^*}) \le \alpha_t.$$

- **Full $\alpha_t$ per metric (zero Bonferroni penalty):** valid under **arbitrary dependence** across correlated per-task metrics. Adding conjunctive metrics lowers power (Type-II), never inflates Type-I.
- **Exact plug-in for online FDR (`SAFFRON`):** mapping each metric to its threshold-aligned $p$-value ($p_s^{\text{eff}} = p_s$ if $\hat{\Delta}_s > 0$ else $1.0$; $p_g^{\text{eff}} = \min(1, 2\,p_{\text{NI}, g})$), the composite $p$-value $p_{\text{IUT}} = \max_{j=1}^K p_j^{\text{eff}}$ is super-uniform under $H_0$ and consumes a single `SAFFRON` step.

### B. Simultaneous & Hybrid Superiority + NI (`metric_policy="holm"`)

When claiming wins across $S \ge 1$ superiority metrics (e.g., *"ship if at least one of $S$ success metrics improves, and list all metrics that improved"*) alongside $G \ge 0$ non-inferiority metrics that must **all** hold (the *"superiority-non-inferiority approach"* of Röhmel et al., 2006; Logan & Tamhane, 2008; see also A/B guardrail analyses in arXiv:2402.11609 and arXiv:2604.09256):

$$H_0 = \left(\bigcap_{s=1}^S H_{0,s}^{\text{sup}}\right) \cup \left(\bigcup_{g=1}^G H_{0,g}^{\text{NI}}\right).$$

- **All $G$ non-inferiority metrics run at full $\alpha_t$ (IUT).**
- **Holm-Bonferroni step-down (Holm, 1979) divides ONLY by $S$ (never by $S + G$):** sort the $S$ superiority $p$-values $p_{(1)} \le \dots \le p_{(S)}$ and claim metric $(k)$ iff $p_{(j)} < \alpha_t / (S - j + 1)$ for all $j \le k$.
- **Valid under arbitrary dependence** across correlated per-task metrics. *(GateAdapt intentionally uses Holm rather than Hochberg, Simes, or Benjamini-Hochberg because LLM metrics on the same tasks can be negatively correlated—e.g. accuracy vs. brevity or helpfulness vs. refusal—violating PRDS.)*
- **Exact plug-in for online FDR (`SAFFRON`):**
  $$p_{\text{comp}} = \max\!\Big(\min\big(1,\, S \cdot p_{(1)}^{\text{sup}}\big),\ \max_{g=1}^G p_g^{\text{eff}}\Big)$$
  is provably super-uniform under the full composite null $H_0$, and $p_{\text{comp}} < \alpha_t$ holds iff the hybrid gate passes (before harm/guardrail/probe vetoes).

### C. Harm Rejection Multiplicity Control

Testing all $K = S + G$ metrics for regression at unadjusted $\alpha_t$ would inflate the false `REJECT` rate toward $K \cdot \alpha_t$. GateAdapt therefore applies Bonferroni harm control at $\alpha_{\text{harm}} = \alpha_t / K$:

- Superiority metric harm: $n \ge \text{min\_n}$, $\hat{\Delta}_s < 0$, and $p_s < \alpha_t / K$.
- Non-inferiority metric harm: $n \ge \text{min\_n}$ and $\text{inferiority\_p}_g < (\alpha_t / K) / 2$.
- Any confirmed harm or guardrail breach returns `REJECT` (`caught_by: "metric_harm"` or `"guardrails"`).
- Metrics that fail to pass without hitting the Bonferroni harm bar still block `COMMIT` (`ABSTAIN_WITH_RECORD`), reporting per-metric `diff`, `p`, `ci`, `blocking_metrics`, and `ni_feasibility`.

### D. Assumptions & Limitations

- **Component validity inheritance:** Within-PR IUT and Holm-Bonferroni preserve exact finite-sample validity whenever their component tests are finite-sample valid (superiority under per-task arm exchangeability, exact Clopper-Pearson zero-win/zero-loss binary NI, and Waudby-Smith & Ramdas diversified betting NI on mixed binary, continuous, and multi-trial per-item panels). Only aggregate-count inputs without per-item rows fall back to the Tango score approximation (binary) or Maurer-Pontil empirical Bernstein (continuous).
- **Cross-PR dependence under `SAFFRON`:** IUT and Holm handle arbitrary **within-PR** correlation across metrics on the same tasks. Cross-PR independence across sequential PRs remains the same documented `SAFFRON` assumption (Ramdas et al., 2018; Zrnic et al., 2021) benchmarked in [`benchmarks/online-fdr/`](../benchmarks/online-fdr/README.md).
- **Upfront input validation:** Every configured metric must cover identical task IDs with finite scores in `[0, 1]` (failing closed with exit code `2` naming missing IDs before any family alpha is spent). Unbiased `pass@k` and `pass^k` are reported only for binary multi-trial metrics.

## 2. CLI, GitHub Action & Python API

### CLI (`gateadapt compare`)

```bash
# Conjunctive IUT (default when S <= 1): primary superiority + secondary NI (full alpha each)
gateadapt compare base.eval cand.eval \
  --metric accuracy:superiority \
  --metric faithfulness:non-inferior:0.03 \
  --metric format:non-inferior:0.02

# Joint non-inferiority across all metrics (full alpha each)
gateadapt compare base.eval cand.eval \
  --metric accuracy:non-inferior:0.03 \
  --metric faithfulness:non-inferior:0.03

# Hybrid simultaneous-win + NI guardrails (Holm divides by S=2 only; NI runs at full alpha)
gateadapt compare base.eval cand.eval \
  --metric accuracy:superiority \
  --metric helpfulness:superiority \
  --metric faithfulness:non-inferior:0.03 \
  --metric-policy holm
```

Policy defaults:
- `S <= 1` superiority metrics: defaults to `--metric-policy iut`.
- `S >= 2` superiority metrics without `--metric-policy`: fails closed (`InputError`, exit `2`) requiring explicit `iut` (co-primary) or `holm` (simultaneous-win).
- `--metric-policy holm` with `S == 0`: fails closed (`InputError`, exit `2`; use `iut`).

### GitHub Action (`action.yml`)

```yaml
- uses: taneemishere/gateadapt-library@v0.11.0
  with:
    mode: compare
    baseline: base.eval
    candidate: cand.eval
    metrics: |
      accuracy:superiority
      faithfulness:non-inferior:0.03
    metric-policy: iut
```

### Python API

```python
from gateadapt import MetricSpec, audit_multi_metric, compare_runs, evaluate_multi_metric

decision = compare_runs(
    "base.eval",
    "cand.eval",
    metrics=[
        MetricSpec("accuracy", mode="superiority"),
        MetricSpec("faithfulness", mode="non_inferior", margin=0.03),
    ],
    metric_policy="iut",
    ledger_path="ledger.jsonl",
)
```

## 3. Ledger Policy Persistence & Re-Audit

- Every multi-metric verdict event in `ledger.jsonl` records `"policy": {"mode": "multi_metric", "metric_policy": ..., "metrics": [...], "guardrails": ...}` alongside `look_spend`/`look_refund` or `fdr_step` events.
- `gateadapt ledger merge` replays read-only PR fragments (`--ledger-read-only` / `--write-fragment`) in merge order and preserves the stored multi-metric policy.
- `audit_multi_metric(ledger_path, artifact_id, metric_results)` re-audits a committed multi-metric artifact against its exact recorded metrics, margins, and guardrails (using Bonferroni harm threshold `alpha / K`). Single-metric `Gate.audit()` fails closed (`InputError`) if asked to audit a multi-metric commit.

## 4. References

- **Berger, R. L. (1982).** Multiparameter hypothesis testing and acceptance sampling. *Technometrics*, 24(4): 295–300.
- **Berger, R. L. & Hsu, J. C. (1996).** Bioequivalence trials, intersection-union tests and equivalence confidence sets. *Statistical Science*, 11(4): 283–319.
- **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2): 65–70.
- **Röhmel, J., Gerlinger, C., Benda, N., & Läuter, J. (2006).** On testing simultaneously non-inferiority in two multiple primary endpoints and superiority in at least one of them. *Biometrical Journal*, 48(6): 916–933.
- **Logan, B. R. & Tamhane, A. C. (2008).** Superiority inferences on individual endpoints following noninferiority testing in clinical trials. *Biometrical Journal*, 50(5): 693–703.
- **U.S. Food and Drug Administration (2022).** *Multiple Endpoints in Clinical Trials: Guidance for Industry* (FDA-2016-D-4460, October 2022; *Multiple Primary Endpoints* and *Co-Primary Endpoints*).
- **Ramdas, A., Zrnic, T., Wainwright, M., & Jordan, M. (2018).** SAFFRON: An adaptive algorithm for online control of the false discovery rate. *ICML 2018* (PMLR 80).
- **Zrnic, T., Ramdas, A., & Jordan, M. I. (2021).** Asynchronous online testing of multiple hypotheses. *JMLR*, 22(33): 1–39.
- **Jeunen, O. et al. / Online Experimentation Guardrails:** *Risk-aware product decisions in A/B tests with multiple metrics* (arXiv:2402.11609); *Nobody Puts Bonferroni in a Corner* (arXiv:2604.09256).
