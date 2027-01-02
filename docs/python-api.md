# Python API, input schemas, and exit codes

## Python API

```python
from gateadapt import Gate, Mutation, load_tasks

gate = Gate(
    run=my_agent,                                # run(task, config) -> score in [0,1]
    dev=load_tasks("tasks_dev.jsonl"),           # decides admission; grows with synthesized items
    probe=load_tasks("tasks_probe.jsonl"),       # fresh items, pre-commit transfer check
    audit=load_tasks("tasks_audit.jsonl"),       # frozen; carries reported claims only
    reserve=load_tasks("tasks_reserve.jsonl"),   # consumable item pool for G2 synthesis
    # generate=my_forge,                         # OR a callable (region_fn, n, rng) -> [Task]
    draws=3, alpha=0.05, seed=0,
    looks=4, items_per_round=24,                 # total budgeted looks (dev + up to 3 G2 rounds)
    cache_path="episodes.json", ledger_path="ledger.jsonl",
)

v = gate.admit(config, Mutation(
    id="prune-weak-hits",
    kind="retrieval_rule",
    patch={"retrieval.min_score": 0.35},          # dotted keys deep-merge
    scope='tags.type == "refusal"',               # or callable: lambda t: ...
))

# re-measure committed mutations; revoke measured harm (ledger events)
gate.audit(config)

# committed set vs base, on the frozen audit deck
gate.audit_report(config)

# where an artifact sits in the lifecycle, one query instead of
# membership checks across the gate's collections
gate.artifact_state("prune-weak-hits")
# {"state": LifecycleState.COMMITTED}
gate.artifact_state("deferred-thing")
# {"state": LifecycleState.DEFERRED, "retries": 1, "max_retries": 4}
gate.artifact_states()   # every known artifact, same shape
```

Subsequent `admit` calls measure each candidate stacked on the current committed harness (the base arm is the admitted state, not the unmutated origin). In superiority mode a second commit must beat the current committed set; in non-inferiority mode it must stay within `-margin` of it.

For offline comparison or external runners from Python, `gateadapt` also exports `compare_runs(base, cand, ...)`, `load_eval_run(path)`, `load_eval_run_multi(path, metrics=...)`, and `command_run(cmd)`.

### Multi-metric comparison and re-auditing

```python
from gateadapt import (
    MetricSpec,
    PairedResult,
    audit_multi_metric,
    audit_multi_metric_runs,
    compare_runs,
    evaluate_multi_metric,
)

# File-based multi-metric comparison (strings or MetricSpec objects; optional per-metric [LO:HI] bounds)
d = compare_runs(
    "base.jsonl",
    "cand.jsonl",
    metrics=["accuracy:superiority", "faithfulness:non-inferior:0.03", "rubric:superiority[1:5]"],
    metric_policy="iut",          # or "holm"
    multiplicity="e-lond",        # "alpha-pool" | "saffron" | "e-lond"
    ledger_path="ledger.jsonl",
    artifact_id="pr-101",
)

# File-based re-audit of a committed multi-metric artifact (also via `gateadapt audit-multi`)
d_audit = audit_multi_metric_runs("ledger.jsonl", "pr-101", "audit_base.jsonl", "audit_cand.jsonl")
# Every Decision (including audit_multi_metric) sets detail["state_after"]

# Or pass pre-built {metric_name: PairedResult} dicts directly:
# audit_multi_metric("ledger.jsonl", "pr-101", {"accuracy": res_acc, "faithfulness": res_faith})
# Mixed ledgers: Gate.audit(cfg, multi_metric_results={"pr-101": ...}) routes multi-metric
# commits directly to audit_multi_metric(); omitting multi_metric_results warns on stderr
# and returns an explicit ABSTAIN_WITH_RECORD (status="unaudited_multi_metric") rather than
# crashing or silently skipping.
```

`compare_runs()` also accepts `bounds="LO:HI"`, `strict_panel_disjoint=True`, `junit_trials=True`, and `junit_time_as_latency=True`. JSON decisions emit canonical `"ci"` and `"ci_level"`; `"ci95"` is a deprecated compatibility alias emitted **only** when `ci_level == 0.95` and is scheduled for removal in `v1.0.0`.

`gateadapt status --ledger ledger.jsonl` prints the same lifecycle map from the command line (pass `--json` for machines). It lists only artifacts known to the ledger, along with their state and details (partner for conditional commits, retry count for deferred). States are `committed`, `conditional`, `deferred`, `expired`, `revoked`, `rejected`, and `unknown` (`gate.artifact_state("never-seen")` returns `LifecycleState.UNKNOWN`). Live membership wins over history, so a revoked-then-recommitted artifact reads `committed`, and every `Decision.detail["state_after"]` carries the post-verdict state.

## Inputs

### Tasks (JSONL)

One JSON object per line. `id` (or alias `task_id`) is required, `tags` (or alias `features`) defines the scope feature surface, and all other fields are passed through to `run` as `task.data` (those reserved keys are stripped from `task.data`).

```jsonl
{"id": "t-001", "tags": {"type": "refusal", "domain": "acme"}, "question": "...", "p": 0.52}
```

### Mutation (YAML or JSON)

```yaml
id: prune-weak-hits
kind: retrieval_rule          # prompt_patch | tool_schema_patch | retrieval_rule |
                              # budget_rule | contract_patch | routing_rule | memory_rule
patch:
  retrieval.min_score: 0.35   # dotted keys deep-merge into the effective config
scope: 'tags.type == "refusal"'
# family: rerank-motif        # optional; declares shared alpha budget.
                              # Without it each mutation spends alone.
# partner: other-mutation-id  # optional; declares a conditional dependency.
                              # Revoked as orphaned if the partner leaves the
                              # committed set (discovered promotions set it too)
```

### Scope DSL

Deterministic, with no model inside.

```
all
tags.type == "refusal"
and(tags.domain == "acme", or(tags.kind == "lookup", num_docs >= 4))
not(tags.needs_refusal == true)
tags.difficulty in ["easy", "medium"]
```

## Exit codes

| code | meaning |
|---|---|
| `0` | commit or scope-corrected (and abstain with `--abstain-ok` / `--fail-on reject`; any verdict with `--fail-on never`) |
| `1` | policy or structural rejection (`reject`, including G0 rejections such as unknown scope features), at least one revocation in `audit`, or a refused fragment merge in `ledger merge` |
| `2` | handled input error (missing or unparseable file, malformed scope syntax, missing runner file/module/callable, duplicate or shared task IDs, mismatched `compare` task sets, invalid CLI pricing or telemetry such as negative cost, corrupt cache or ledger, or missing ledger path for `status` or `audit`) |
| `3` | abstain (`abstain_with_record`, not enough evidence) |
| `4` | handled execution error (`run()` or `--cmd` failed or returned an invalid score outside `[0, 1]`, an existing runner module failed during import including bad env pricing inside `examples/live_agent.py`, `generate()` raised, or `--budget-usd` stopped execution before dispatch) |

Handled errors print one line (`gateadapt: error: ...`) with no traceback. Unexpected exceptions are not guaranteed to follow this table. Setting `GATEADAPT_DEBUG` to any non-empty value re-raises tracebacks and alters normal exit handling. `sequence` reports where each artifact ended, so a promoted abstain counts as passed and a revoked commit as failed. `gateadapt --version` prints the installed version.
