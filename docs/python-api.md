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
    looks=4, items_per_round=24,                 # G2: synthesis rounds, fresh items per round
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

Subsequent `admit` calls measure each candidate stacked on the committed harness. The base arm is the current admitted state, so a second commit must beat the first, not the unmutated origin.

For offline comparison or external runners from Python, `gateadapt` also exports `compare_runs(base, cand, ...)`, `load_eval_run(path)`, and `command_run(cmd)`.

`gateadapt status --ledger ledger.jsonl` prints the same lifecycle map from the command line (pass `--json` for machines). It lists every artifact the ledger knows, its state, and its details (partner for conditional commits, retry count for deferred). States are `committed`, `conditional`, `deferred`, `expired`, `revoked`, `rejected`, and `unknown`. Live membership wins over history, so a revoked-then-recommitted artifact reads `committed`, and every `Decision.detail["state_after"]` carries the post-verdict state.

## Inputs

### Tasks (JSONL)

One JSON object per line. `id` is required, `tags` is the scope feature surface, and everything else is passed through to `run` as `task.data`.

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
| `0` | commit or scope-corrected (and abstain with `--abstain-ok`) |
| `1` | reject, or refused fragment merge in `ledger merge` |
| `2` | bad input (missing or unparseable file, bad scope, duplicate or shared task IDs, mismatched `compare` task sets, invalid pricing or telemetry, corrupt cache or ledger, or missing ledger path for `status` or `audit`) |
| `3` | abstain (not enough evidence) |
| `4` | agent failure (`run()` or `--cmd` failed, returned a score outside `[0, 1]`, module failed to import, `generate()` raised, or `--budget-usd` stopped execution before dispatch) |

Errors print one line (`gateadapt: error: ...`) with no traceback. Set `GATEADAPT_DEBUG=1` to see the traceback. `sequence` reports where each artifact ended, so a promoted abstain counts as passed and a revoked commit as failed. `gateadapt --version` prints the installed version.
