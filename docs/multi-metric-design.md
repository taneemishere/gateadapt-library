# Design: Multi-Metric Gating (Planned, Post-v0.10.0)

Real evaluation suites (Inspect AI, promptfoo, Harbor, Braintrust, LangSmith) routinely record several scores per task—for example `accuracy`, `faithfulness`, and `format_compliance`. Today GateAdapt gates one primary metric (`--scorer`) alongside cost, latency, and zero-tolerance safety guardrails.

This document specifies the statistical and API design for multi-metric gating, separating **conjunctive** gates (where every metric must pass) from **simultaneous-win** gates (where wins are claimed across multiple metrics).

## 1. Statistical foundation: IUT vs. Holm-Bonferroni

Choosing the right multiplicity rule depends on the composite null hypothesis—applying Bonferroni blindly to conjunctive gates wastes power, while omitting adjustment on simultaneous-win claims inflates false positives.

### A. Conjunctive gating: Intersection-Union Test (IUT) — full `α` per metric

Two common CI policies are **conjunctive** (`COMMIT` iff *every* metric $j \in \{1, \dots, M\}$ passes):

1. **Primary superiority + secondary non-inferiority:**
   - Primary metric $1$: $H_{0,1}: \text{arms exchangeable}$ (or $\Delta_1 \le 0$), rejected when $p_1 < \alpha$ and $\hat{\Delta}_1 > 0$.
   - Secondary metrics $j = 2, \dots, M$: $H_{0,j}: \Delta_j \le -m_j$, rejected when $p_{\text{NI}, j} < \alpha$.
2. **Joint non-inferiority (model / cost / latency swaps):**
   - Every metric $j = 1, \dots, M$: $H_{0,j}: \Delta_j \le -m_j$, rejected when $p_{\text{NI}, j} < \alpha$.

In both cases, the composite null is the **union** $H_0 = \bigcup_{j=1}^M H_{0,j}$ (the change fails at least one requirement), and the rejection region is the **intersection** $\bigcap_{j=1}^M \{p_j < \alpha\}$.

By Berger's (1982) **Intersection-Union Test** theorem, if each component test has level $\le \alpha$, then for every $\theta \in H_0$ there exists at least one $j^*$ with $\theta \in H_{0, j^*}$, so:

$$P_\theta\!\left(\bigcap_{j=1}^M \{p_j < \alpha\}\right) \le P_\theta(p_{j^*} < \alpha) \le \alpha.$$

- **No Bonferroni or Holm penalty:** every metric runs at full $\alpha$, under **arbitrary dependence** between correlated per-task metrics.
- **Exact plug-in for online FDR (`SAFFRON`):** the composite IUT $p$-value $p_{\text{IUT}} = \max_{j=1}^M p_j$ is super-uniform under $H_0$ ($P_\theta(\max_j p_j \le u) \le P_\theta(p_{j^*} \le u) \le u$), so a conjunctive multi-metric PR consumes a **single** `SAFFRON` step with $p = p_{\text{IUT}}$.

### B. Simultaneous-win claims: Holm-Bonferroni — FWER control

A different policy is **disjunctive / simultaneous superiority**: testing $M$ metrics and admitting or reporting wins on whichever metrics pass (e.g., *"ship if any metric improves, and list all metrics that improved"*).

Here the global null is the **intersection** $H_0 = \bigcap_{j=1}^M H_{0,j}$ (no metric improved), and claiming a false win on *any* metric is a Type-I error. GateAdapt must therefore apply **Holm-Bonferroni** step-down adjustment across the sorted $p$-values $p_{(1)} \le \dots \le p_{(M)}$:

- Reject $H_{0,(k)}$ iff $p_{(j)} < \alpha / (M - j + 1)$ for all $j \le k$.
- Valid under **arbitrary dependence** across correlated per-task metrics (unlike Benjamini-Hochberg).
- For `SAFFRON`, the global intersection $p$-value is $p_{\text{Bonf}} = \min(1, M \cdot p_{(1)})$, which is super-uniform under $H_0$.

### C. Harm / rejection rule across metrics

Across both policies, a candidate is `REJECT`ed if **any** metric exhibits a significant regression (or violates a cost/latency/safety guardrail):
- In superiority metrics: significant negative effect ($\hat{\Delta}_j < 0$ and $p_j < \alpha_{\text{harm}}$).
- In non-inferiority metrics: significant inferiority ($\text{inferiority\_p}_j < \alpha / 2$, i.e. upper CI below $-m_j$).
- If no metric triggers `REJECT` and the `COMMIT` condition is not met, the verdict is `ABSTAIN_WITH_RECORD`, listing per-metric `p`, `ci`, and `ni_feasibility` / `needed` diagnostics so users see exactly which metric blocked admission.

## 2. Proposed CLI & Python API

### Metric spec format

```bash
# Conjunctive IUT: primary superiority + secondary non-inferiority (full alpha each)
gateadapt compare base.eval cand.eval \
  --metric accuracy:superiority \
  --metric faithfulness:non-inferior:0.03 \
  --metric format:non-inferior:0.02

# Joint non-inferiority across all metrics (full alpha each)
gateadapt compare base.eval cand.eval \
  --metric accuracy:non-inferior:0.03 \
  --metric faithfulness:non-inferior:0.03

# Simultaneous superiority claims (Holm-Bonferroni across metrics)
gateadapt compare base.eval cand.eval \
  --metric accuracy:superiority \
  --metric helpfulness:superiority \
  --metric-policy holm
```

Default `--metric-policy`:
- `iut` (conjunctive: all metrics must pass at full `α`) whenever all metrics are `non-inferior` or there is one `superiority` primary plus `non-inferior` secondaries.
- Explicit `--metric-policy holm` required when claiming simultaneous wins across multiple `superiority` metrics (failing closed with `InputError` if multiple `superiority` metrics are supplied without specifying `iut` vs `holm`).

### Python API

```python
@dataclass(frozen=True)
class MetricSpec:
    name: str
    mode: Literal["superiority", "non_inferior"] = "superiority"
    margin: float | None = None
```

- `compare_runs(..., metrics: Sequence[MetricSpec] | None = None, metric_policy: Literal["iut", "holm"] = "iut")`
- Live `Gate` runners may return `dict[str, float]` (all values in `[0, 1]`) when `metrics` is configured; existing `float` return values remain unchanged for single-metric gates.

## 3. Ledger & Re-audit Compatibility

- Store the full `metrics` specification and `metric_policy` inside the verdict event's `policy` field in `ledger.jsonl`, mirroring the existing `mode` / `margin` / `guardrails` persistence.
- `gate.audit()` re-audits committed artifacts under their stored multi-metric policy, revoking on harm or NI failure on any tracked metric.
- Single-metric ledgers remain 100% backward-compatible.
