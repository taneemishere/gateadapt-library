# GateAdapt

**CI for agent changes.** You supply

1. `run(task, config) -> score`, your agent's eval on one task
2. a tasks file (JSONL) with tags, split into **dev**, **probe**, and
   **audit** decks
3. a **mutation** with `id`, `kind`, `patch`, and a deterministic **scope**

Every change declares where it claims to help (its scope). It is tested
only there, on paired runs (same task, same draw, before vs after). The
gate answers

- **COMMIT** if the change measurably helps in its declared scope and the
  gain carries over to fresh probe items
- **REJECT** if it harms, leaks held-out data, or is structurally invalid
- **ABSTAIN** when there is not enough evidence yet. The verdict reports
  how much more evidence is needed
- **SCOPE-CORRECTED COMMIT** when the effect is real but confined to a
  subregion. The gate admits the change on the narrower scope instead of
  crediting the whole claim

Committed changes are re-measured later and can be **revoked**. Every
verdict and revocation is appended to `ledger.jsonl`; the decision log is
part of the artifact.

Abstaining is a real outcome. The gate exists because whole-suite
pass-rate diffs are noisy (in the AutoHarness dev20 panel, 6 of 20 tasks
flipped on an *unchanged* harness), and certifying noise is worse than
admitting nothing.

**How it works.** The gate is a staged pipeline. G0 validates the
mutation and its scope before a single episode runs. G1 makes a paired
measurement on the declared region only, same task and same draw slot on
both arms, then a transfer probe on fresh items catches dev-only gains.
When the dev look can't decide, G2 spends a per-family alpha budget on
direction-blind fresh items until the cumulative pool resolves. After
every commit, G3 re-measures the committed set. Pairwise probes catch
mutations that cancel each other, deferred artifacts get promoted when
their partner arrives, and drift audits revoke what stopped working.

**Worked benchmark proof.** See
[`benchmarks/terminal-bench/`](benchmarks/terminal-bench/README.md) for a
reproducible 288-episode Terminal-Bench 2.0 proof (Harbor + NVIDIA NIM, 24
tasks × 3 trials across 4 PR scenarios) comparing naive pass-rate thresholds
against `gateadapt==0.8.0` — including noisy-PR abstention, model-swap
regression blocking, scaffold commit + cost-guardrail rejection, and
concurrent-PR merge-order alpha refusal.

## Install

```bash
pip install gateadapt            # use it
pip install -e ".[dev]"          # hack on it (editable + pytest)
```

## 5-minute quickstart

The package ships a deterministic toy agent (no API key, zero compute).
After `pip install gateadapt`, copy the examples into the current
directory. In a clone of the repo they are already there.

```bash
gateadapt init                   # writes ./examples
```

```bash
gateadapt admit examples/mutations/refusal_contract.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl \
    --run examples/toy_agent.py:run \
    --ledger ledger.jsonl
```

```
verdict: abstain_with_record
  region: 24/48 items · paired diff +0.208 (se 0.085, p 0.0625) · wins 5 losses 0
  95% CI: [-0.009, +0.394]
  underpowered: have 24 in-scope · need ~1 more decisive pair, best case at ±0.21
```

The effect is real but the evidence is thin. Five wins and zero losses is
too few discordant pairs to certify at this alpha, so the gate asks for
more evidence instead of trusting a lucky z tail. The interval still
includes 0. That is not a coincidence: the interval is the inversion of
the exact test that decided, taken at the look's own level, so the two
can never tell different stories. The exit code is 3, which means unknown,
not passed. Feed it a reserve deck and the synthesis loop supplies the
missing items.

```bash
gateadapt admit examples/mutations/refusal_contract.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl \
    --reserve examples/tasks_reserve.jsonl \
    --run examples/toy_agent.py:run
```

```
verdict: commit
  fresh test pool: 24 items · paired diff +0.292 (se 0.095, p 0.0156) · wins 7 losses 0
  97.5% CI: [+0.020, +0.522]
  synthesis round 1: drew 24 fresh · test pool 12 · diff +0.250 (p 0.2500 @ α 0.025) · inconclusive
  synthesis round 2: drew 24 fresh · test pool 24 · diff +0.292 (p 0.0156 @ α 0.025) · commit
```

Try the other demo mutations; they cover the full verdict space.

| mutation | verdict | why |
|---|---|---|
| `refusal_contract.yaml` | `abstain_with_record`, then `commit` with `--reserve` | +0.21 on refusals, too few discordant pairs alone |
| `always_answer.yaml` | `reject` | −0.21 paired diff, 0 wins 10 losses |
| `topk_boost.yaml` | `abstain_with_record` | +0.04 on 24 items, underpowered |
| `prune_hits.yaml` | `scope_correct` | helps only `tags.domain == "acme"` |
| `memoize_dev.yaml` | `reject` | helps dev, harms fresh items, so the transfer probe catches it |
| `answer_lift.yaml` | `commit` (via G2) | underpowered on dev, synthesis resolves it |

`answer_lift` shows G2. The effect is too weak to certify at dev scale, so
the gate draws fresh items and the cumulative test pool resolves it. The
lift is uniform across answer items, so the gate does not narrow it.

```bash
gateadapt admit examples/mutations/answer_lift.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl \
    --reserve examples/tasks_reserve.jsonl \
    --items-per-round 96 \
    --run examples/toy_agent.py:run
```

```
verdict: commit
  fresh test pool: 48 items · paired diff +0.146 (se 0.051, p 0.0156) · wins 7 losses 0
  97.5% CI: [+0.010, +0.273]
  synthesis round 1: drew 96 fresh · test pool 48 · diff +0.146 (p 0.0156 @ α 0.025) · commit
```

The verdict rests on the fresh test pool, so that is the measurement the
first line shows, not the dev look that triggered synthesis. No reserve deck?
Pass `--generate examples/toy_agent.py:generate`, a callable
`(region_fn, n, rng) -> [Task]` that mints in-region items. In a real
deployment this is where your task forge goes.

### The lifecycle story (G3)

Feed a *stream* of mutations through one persistent gate.

```bash
gateadapt sequence \
    examples/mutations/needs_pair_a.yaml \
    examples/mutations/needs_pair_b.yaml \
    --config examples/config.yaml --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl --run examples/toy_agent.py:run
```

```
needs-pair-a:
verdict: abstain_with_record        # inert alone, so it is deferred, not dead
  region: 48/48 items · paired diff +0.000 (se 0.000, p 1.0000) · wins 0 losses 0
  95% CI: [-0.055, +0.055]
  underpowered: have 48 in-scope · need ~6 more decisive pairs, best case at ±0.05
needs-pair-b:
verdict: commit
  region: 48/48 items · paired diff +0.208 (se 0.059, p 0.0020) · wins 10 losses 0
  95% CI: [+0.080, +0.332]
  transfer probe: pass
  lifecycle: promoted deferred needs-pair-a (conditional gain +0.208 with needs-pair-b)
```

`sequence` runs the files in the order given, and its exit code reports
where each artifact ended. Here both end committed, so it exits 0.

The abstained artifact was not wrong. It was an interaction arriving
before its partner. When the partner commits, the gate measures it
*conditionally* and promotes it without spending a budgeted look. The
opposite case also exists.

```bash
gateadapt sequence examples/mutations/conflict_a.yaml examples/mutations/conflict_b.yaml \
    --config examples/config.yaml --tasks examples/tasks_dev.jsonl \
    --probe examples/tasks_probe.jsonl --run examples/toy_agent.py:run
```

```
conflict-a:
verdict: commit
  region: 48/48 items · paired diff +0.208 (se 0.059, p 0.0020) · wins 10 losses 0
  95% CI: [+0.080, +0.332]
  transfer probe: pass
conflict-b:
verdict: reject
  region: 48/48 items · paired diff +0.208 (se 0.059, p 0.0020) · wins 10 losses 0
  95% CI: [+0.080, +0.332]
  caught by: transfer_probe (no_transfer: probe diff +0.000 on 48 items)
```

On top of `conflict-a`, `conflict-b` still gains on dev, but fresh items
show nothing, so the transfer probe rejects it before it is committed.
When a cancelling pair does get committed (for example, admitted without
a probe deck), the G3 pairwise probe finds the joint below the additive
expectation and revokes both (`lifecycle: revoked conflict-a
(interaction_conflict)`).

### Live substrate (real LLM episodes)

The same gate drives a real model. `run(task, config)` is a contract, and
`gateadapt.live` turns any `.chat(messages)` client into one.
`gateadapt.llm` ships a stdlib OpenAI-compatible client with a hard
token-bucket rate limiter (default 36 rpm), transient-retry reported on
stderr, and a 600-second wall-clock deadline per call, so a stalled
request becomes a retry instead of a hung process. A
mutation's `patch` reaches the wire per call. Supported keys are
`system_prompt`, `prompt_suffix`, `temperature`, `max_tokens`, `seed`,
and `model`.

```bash
gateadapt admit examples/mutations/strict_answers.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_live_dev.jsonl \
    --probe examples/tasks_live_probe.jsonl \
    --run examples/live_agent.py:run \
    --draws 1 --ledger live_ledger.jsonl --cache live_episodes.json
```

```
verdict: abstain_with_record
  region: 8/16 items · paired diff +0.625 (se 0.183, p 0.0625) · wins 5 losses 0
  95% CI: [-0.027, +1.000]
  underpowered: have 8 in-scope · need ~1 more decisive pair, best case at ±0.62
```

That was a real run on nemotron-3-ultra-550b via NIM (key from
`NVIDIA_API_KEY` or `GATEADAPT_NVAPI_KEYFILE`), 16 API calls, 36 seconds
of wall time. The model's verbose "2 + 2 = 4" fails `exact_match("4")`.
The output contract fixes 5 of the 8 answer items, which is still too few
discordant pairs to commit. The episode cache keys each call by (task,
config) fingerprint, so a rerun measures nothing twice. You can interrupt
and resume freely; replaying this run from the cache took 0 seconds and
printed the same verdict.

Temperature 0 is not bitwise deterministic on a hosted endpoint. The
same mutation fixed 4 of 8 items on 2026-11-19 and 5 of 8 on 2026-11-21.
That is why the gate pairs both arms on the same items and asks for
discordant pairs, not a single lucky run.

Every row below is a real v0.6 run on 2026-11-22 with the same model,
temperature 0 and `--draws 1`, each mutation on a fresh ledger and a fresh
cache. Live runs reached all four verdicts. Next to the v0.5 run a day
earlier, every verdict held; `single_word` moved from 6-0 to 7-0 and the
stacked `live_unknown` reject from 0-6 to 0-7.

| live mutation | verdict | evidence |
|---|---|---|
| `strict_answers` | `abstain_with_record` | +0.625 on answers, 5 wins 0 losses, p=0.0625 |
| `refusal_contract_live` | `commit` | +1.000 on refusals, 8 wins 0 losses, p=0.0078, transfer probe pass |
| `single_word` | `commit` | +0.875 on answers, 7 wins 0 losses, p=0.0156, transfer probe pass |
| `context_only` | `scope_correct` | declared `all`, narrowed to `tags.type == "refusal"` (inside +1.000 on 8, outside +0.000 on 8) |
| `refuse_if_unsure` | `scope_correct` | declared `all`, narrowed to `tags.type == "refusal"` the same way |
| `temp_tune` | `abstain_with_record` | +0.000 on 8 items, 0 wins 0 losses |
| `terse_check` | `abstain_with_record` | +0.000 on 8 items, 0 wins 0 losses |
| `live_unknown` | `abstain_with_record` | +0.000 on its own, the verbose baseline already fails every answer item |
| `brief_answer` | `commit` via **G2** | one round of 22 LLM-minted items, fresh test pool of 11 at +0.636, 7 wins 0 losses, p=0.0156 at α 0.025 |
| sequence, then `live_unknown` | `reject` | stacked on committed `single_word`, −0.875, 0 wins 7 losses, p=0.0156 |

The sequence ran `refusal_contract_live`, `strict_answers`, `single_word`
and `live_unknown` in that order. It committed, deferred, committed and
rejected. When `single_word` committed, the deferred `strict_answers` was
re-measured against it and stayed deferred. `gateadapt audit` on the
probe deck then kept both commits, and `gateadapt status` rebuilt the same
states from the ledger.

The G3 conditional promotion also runs live. `normalize_numbers` is a
harness output stage that turns a one-word number reply ("Two") into
digits ("2"). On the model's verbose answers it does nothing, so it
abstains and waits on the deferred queue. `single_word_pair` makes the
model answer in one word, and once it commits, the deferred artifact is
re-measured against it and promoted.

```bash
gateadapt sequence \
    examples/mutations/normalize_numbers.yaml \
    examples/mutations/single_word_pair.yaml \
    --config examples/config.yaml \
    --tasks examples/tasks_live_pair_dev.jsonl \
    --probe examples/tasks_live_pair_probe.jsonl \
    --run examples/live_agent.py:run --draws 1
```

```
normalize_numbers:
verdict: abstain_with_record
  region: 16/16 items · paired diff +0.000 (se 0.000, p 1.0000) · wins 0 losses 0
  95% CI: [-0.154, +0.154]
  underpowered: have 16 in-scope · need ~6 more decisive pairs, best case at ±0.05
single_word_pair:
verdict: commit
  region: 16/16 items · paired diff +0.625 (se 0.125, p 0.0020) · wins 10 losses 0
  95% CI: [+0.239, +0.901]
  transfer probe: pass
  lifecycle: promoted deferred normalize_numbers (conditional gain +0.250 with single_word_pair)
```

The +0.250 is the four small-number items out of 16 on the probe deck,
the ones single-word mode writes as words. `gateadapt status` then
reports `normalize_numbers conditional partner=single_word_pair`, so if
`single_word_pair` is ever revoked, the orphan check revokes it too.
NIM throttled this account below its nominal 40 rpm during these runs;
`GATEADAPT_MAX_RPM` lowers the client's ceiling (12 was used here).

Temperature 0 is the live example's default; `GATEADAPT_LLM_TEMPERATURE`
overrides it.

Episode caches are namespaced by ambient client params. The chain is
`run.__qualname__` → `RunSurface.name` → cache key, and it covers model,
temperature, seed, and max_tokens. Switching `GATEADAPT_LLM_MODEL` or
temperature never serves stale episodes. The key also carries a hash of
the agent's code, the `--run` file plus anything passed with `--code
PATH`, so editing your agent measures it fresh instead of serving scores
cached from the old code. `--name` pins the key by hand. G2 batches from
`--generate` are cached too, so a rerun replays the same generated items
instead of paying the generator again.

```python
from gateadapt.llm import NvidiaNIMClient        # or any .chat() client
from gateadapt.live import live_run, exact_match, llm_judge, llm_generate

llm = NvidiaNIMClient.from_env(max_rpm=36)      # hard-capped under the 40 rpm tier
run = live_run(llm, exact_match())              # or contains(), predicate(fn), llm_judge(llm)
gate = Gate(run=run, dev=..., probe=..., generate=llm_generate(llm, describe="..."))
```

Then replay AutoHarness's shipped optimization history (bundled panels,
zero compute).

```bash
gateadapt replay --model both
gateadapt power --effect 0.10          # how many in-scope tasks a verdict needs
gateadapt power --effect 0.10 --tasks examples/tasks_dev.jsonl --scope 'tags.type == "answer"'
gateadapt status --ledger ledger.jsonl # lifecycle state of every artifact in the log
```

## Bring your own eval runner (`compare` and `--cmd`)

Already running evals with Inspect AI, promptfoo, Harbor, pytest (via
CTRF output such as `pytest-ctrf`, not JUnit XML), or a custom script?
You do not need to rewrite your agent into a Python
`run(task, config)` function. Pass two pre-recorded runs directly to
`gateadapt compare` and the exact same gate (exact McNemar / z-test,
level-matched CI, scope narrowing, transfer probe, G2 reserve synthesis,
and family alpha budgets) decides on them:

```bash
gateadapt compare baseline.eval candidate.eval                # Inspect AI (.eval zip or .json)
gateadapt compare base.json cand.json --scorer accuracy       # promptfoo JSON/JSONL
gateadapt compare jobs/base_run jobs/cand_run                 # Harbor job dirs or result.json
gateadapt compare base.jsonl cand.jsonl --scope 'tags.type == "refusal"'
gateadapt compare base.csv cand.csv --tasks tasks.jsonl --probe-base p_base.csv --probe-cand p_cand.csv
```

Supported formats (auto-detected, or explicit via `--format`):
`jsonl` (and JSON arrays), `csv`, `inspect` (`.eval` zip or `.json`),
`promptfoo` (JSON/JSONL), `harbor` (job directory or summary
`result.json`), and `ctrf` (`ctrf.json`). Baseline and candidate task
sets must match by default so dropped/errored cases cannot hide; pass
`--intersect` to pair on shared ids explicitly. Pass `--json` for
machine-readable output or `--ledger ledger.jsonl` to record verdicts
and enforce family budgets.

For non-Python agents (TypeScript, Go, Rust, shell wrappers) that you
want GateAdapt to drive live through `admit`, `sequence`, or `audit`,
pass `--cmd` instead of `--run`:

```bash
gateadapt admit mutation.yaml --config config.yaml --tasks dev.jsonl \
    --cmd "node eval_one.mjs" --code src/ --cache episodes.json
```

GateAdapt sends one JSON line on stdin (`{"task": ..., "config": ...}`)
and reads a score in `[0, 1]` from stdout (`{"score": 1.0}`,
`{"passed": true}`, or a bare number). A non-zero exit, timeout, or bad
output exits `4` (never `1`).

In Python, `compare_runs(base, cand, ...)`, `load_eval_run(path)`, and
`command_run(cmd)` expose the same adapters directly.

## Non-inferiority mode and guardrails

Default mode (`--mode superiority`) asks whether quality went **up**.
For model-tier downgrades, refactors, and latency or prompt cleanups,
pass `--mode non-inferior --margin 0.02` to certify that quality did
**not drop by more than the margin** (lower confidence bound strictly
above `-margin`, inverted from `non_inferiority_p`: exact Clopper-Pearson
for zero-win/zero-loss binary panels, a boundary-guarded Tango score
interval for mixed binary panels, and Maurer-Pontil empirical Bernstein
for continuous bounded scores in `[-1, 1]`):

```bash
gateadapt compare prod.jsonl cheaper_model.jsonl \
    --mode non-inferior --margin 0.02 \
    --max-cost 0.005 --max-p95-latency-ms 400 \
    --zero-tolerance pii_leak --zero-tolerance blocked_tool
```

Guardrails also work in superiority mode and on live `--run` / `--cmd`
agents (return `{"score": 1.0, "cost_usd": 0.002, "latency_ms": 180, "violations": []}`
instead of a bare float):

- `--max-cost USD` and `--max-cost-increase-pct PCT` cap candidate mean
  cost per task (absolute or relative to baseline).
- `--max-p95-latency-ms MS` and `--max-latency-increase-pct PCT` cap
  candidate p95 tail latency.
- `--zero-tolerance RULE` (repeatable, or `*` for any violation) checks
  matching candidate violation labels reported by the runner or present
  in supported logs, including measured probe records. Missing labels
  are not evidence of safety; GateAdapt does not detect violations
  itself.
- When a cost or latency limit is configured, both arms must provide
  valid nonnegative values for the metric on every measured pair;
  partial, missing, NaN, or negative values are input errors (exit `2`,
  spending no alpha). Offline `compare` preflights all supplied in-scope
  dev/probe/reserve pairs before measurement.
- The NI transfer probe can veto on a guardrail breach or statistically
  significant margin-exceeding harm (upper bound below `-margin`); with
  fewer than four paired probe items it does not statistically veto on
  quality (configured guardrails still run on available pairs), and it
  is not a second NI certification.

## In your CI

### Drop-in GitHub Action

The repo ships a composite GitHub Action (`action.yml`) that runs either
`compare` (on pre-recorded eval outputs) or `admit` (live runner), writes
the Markdown verdict table to `$GITHUB_STEP_SUMMARY`, posts and updates a
single sticky PR comment with the verdict, confidence interval, and
flipped tasks (sticky comments require `pull-requests: write`, so
ordinary fork PRs may only receive a job summary), optionally writes
JUnit XML, and maps `ABSTAIN` (exit 3) to a warning unless
`fail-on-abstain: "true"` is set:

```yaml
permissions:
  contents: read
  pull-requests: write

jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Run your evals
        run: ./run_evals.sh   # writes base.eval and cand.eval (or jsonl/csv/promptfoo/harbor)
      - uses: taneemishere/gateadapt-library@v0.8.0
        with:
          mode: compare
          baseline: base.eval
          candidate: cand.eval
          junit-path: gateadapt-junit.xml
          fail-on-abstain: "false"
```

Leaving `version` unset installs the bundled GateAdapt package matching
the Action ref (set `version: "0.8.0"` to pin a specific PyPI release).
To test unreleased source, first install GateAdapt from your chosen
checkout in the same Python environment the Action will use, then set
`version: skip`. Use a matching Action ref for the preinstalled CLI.

### Machine outputs and parallel execution

`admit`, `compare`, `sequence`, and `audit` all support `--json`,
`--json-out PATH`, `--markdown`, `--junit PATH`, and `--summary-file PATH`
(each file flag overwrites its target path; in `--json` / `--markdown`
mode, Python `print()` output from a live runner is routed to stderr so
stdout stays parseable — use `--json-out PATH` when a runner spawns
subprocesses or writes directly to OS file descriptors). On live runs
(`admit`, `sequence`, `audit`), pass `--workers N` to evaluate tasks
concurrently across threads while keeping deterministic slot assignment
and thread-safe single-process caching and rate limiting (assuming a
deterministic, thread-safe runner).

### Manual workflow recipe

`admit` exits 0 on commit or scope-correct, 1 on reject, and 3 on
abstain. The exit code is the gate. The recipe for a harness repo is to have your
PR workflow render the proposed harness edit as a mutation YAML (`patch:`
holds the diff's effective-config change) and then run the measurement.
The repo's `.github/workflows/gateadapt.yml` dogfoods exactly this
pattern on the toy agent. Note that `--run` and `--cmd` execute repo code:
always run them on `pull_request` (never `pull_request_target` with
secrets or write credentials on an untrusted checkout). For a live
workload it looks like this.

```yaml
name: gate
on:
  pull_request:
    paths: ["harness/**", "mutations/**"]    # your harness + mutation files

permissions:
  contents: write                            # push PR fragment to same-repo PR head branch
  pull-requests: write

jobs:
  admit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }

      - uses: actions/cache@v4               # episodes are the spend; keep them
        with:
          path: episodes.json
          key: gateadapt-${{ github.sha }}
          restore-keys: gateadapt-

      - run: pip install gateadapt

      - name: Fetch main's authoritative ledger snapshot
        run: |
          git fetch origin main --depth=1
          git show origin/main:eval/ledger.jsonl > /tmp/main-ledger.jsonl 2>/dev/null || : > /tmp/main-ledger.jsonl

      - name: Measure the harness change (read-only PR job)
        env:
          NVIDIA_API_KEY: ${{ secrets.NVIDIA_API_KEY }}
          HEAD_REF: ${{ github.head_ref }}
          GITHUB_PR_NUMBER: ${{ github.event.pull_request.number }}
        run: |
          set +e
          # Read main's ledger without mutating it; write a PR-keyed fragment
          # (pr-<number>-<mutation>-<hash>.json) that stays stable across rebases.
          gateadapt admit "mutations/${HEAD_REF}.yaml" \
            --config harness/config.yaml \
            --tasks eval/dev.jsonl \
            --probe eval/probe.jsonl \
            --reserve eval/reserve.jsonl \
            --run harness/agent.py:run \
            --draws 1 --ledger /tmp/main-ledger.jsonl --ledger-read-only \
            --fragment-dir /tmp/pr-fragments --pr-number "$GITHUB_PR_NUMBER" \
            --cache episodes.json --markdown > gateadapt-summary.md
          rc=$?
          # abstain (3) is unknown: surface it without failing the build
          if [ $rc -eq 3 ]; then echo "::warning::gateadapt abstained, not enough evidence"; exit 0; fi
          exit $rc

      - name: Persist PR fragment on the PR head branch (same-repo PRs)
        if: always() && github.event.pull_request.head.repo.full_name == github.repository
        env:
          HEAD_REF: ${{ github.head_ref }}
          HEAD_SHA: ${{ github.event.pull_request.head.sha }}
          PR_NUMBER: ${{ github.event.pull_request.number }}
        run: |
          # Publish ONLY the fragment onto the exact evaluated PR head SHA via a
          # clean worktree. Reject if the remote PR head moved while the job ran,
          # and use an explicit non-force push so any later move is also rejected.
          if ! compgen -G "/tmp/pr-fragments/pr-${PR_NUMBER}-*.json" >/dev/null; then exit 0; fi
          git fetch origin "refs/heads/${HEAD_REF}:refs/remotes/origin/${HEAD_REF}"
          REMOTE_SHA=$(git rev-parse "refs/remotes/origin/${HEAD_REF}")
          if [ "$REMOTE_SHA" != "$HEAD_SHA" ]; then
            echo "::error::PR head moved ($HEAD_SHA -> $REMOTE_SHA); refusing to publish stale fragment"
            exit 1
          fi
          git worktree add --detach /tmp/pr-head "$HEAD_SHA"
          trap 'git worktree remove --force /tmp/pr-head 2>/dev/null || true' EXIT
          mkdir -p /tmp/pr-head/eval/ledger.d
          cp /tmp/pr-fragments/pr-"${PR_NUMBER}"-*.json /tmp/pr-head/eval/ledger.d/
          git -C /tmp/pr-head config user.name "gateadapt[bot]"
          git -C /tmp/pr-head config user.email "gateadapt[bot]@users.noreply.github.com"
          git -C /tmp/pr-head add eval/ledger.d/
          if ! git -C /tmp/pr-head diff --cached --quiet; then
            git -C /tmp/pr-head commit -m "gateadapt: update PR #${PR_NUMBER} fragment [skip ci]"
            git -C /tmp/pr-head push origin "HEAD:refs/heads/${HEAD_REF}"
          fi
```

Then, on `push` to `main` (with full history fetched), serialize replay with `concurrency` and loop against the latest `origin/main` on any non-fast-forward push conflict: enumerate **all** pending files in `eval/ledger.d/*.json` in **original first-parent merge priority** (tracking `A`/`D` lifecycle transitions along `--reverse --first-parent`, so refreshing or rewriting a pending fragment replays its current file content **without** moving it behind later PRs, while an explicit deletion followed by reintroduction gets the new introduction position), replay them into `eval/ledger.jsonl`, commit any accepted ledger updates and deletions of merged fragments even if a later fragment was refused, and exit non-zero so refused fragments stay visible in `eval/ledger.d/`. If branch protection blocks direct `GITHUB_TOKEN` pushes to `main`, supply a GitHub App token or bot PAT with bypass permission to `actions/checkout` (for example `token: ${{ secrets.LEDGER_BOT_TOKEN }}`):

```yaml
# .github/workflows/gateadapt-merge.yml (runs on push to main)
name: gateadapt-merge
on:
  push:
    branches: [main]

concurrency:
  group: gateadapt-ledger-main
  cancel-in-progress: false

permissions:
  contents: write                            # or pass a GitHub App / bot token for protected main

jobs:
  merge-ledger:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
          # token: ${{ secrets.LEDGER_BOT_TOKEN }}   # uncomment when protected main disallows GITHUB_TOKEN pushes

      - run: pip install gateadapt

      - name: Replay pending PR ledger fragments in merge order
        run: |
          # Reload latest origin/main and replay all pending fragments in original
          # first-parent merge priority (A/D lifecycle: modifications keep priority;
          # explicit deletion + reintroduction takes the new position). Retry on
          # non-fast-forward push conflicts so overlapping pushes never strand fragments.
          for attempt in 1 2 3 4 5; do
            git fetch origin main
            git reset --hard origin/main
            mapfile -t FRAGS < <(
              git log --reverse --first-parent --no-renames --name-status --diff-filter=AD --pretty=format: HEAD -- 'eval/ledger.d/*.json' \
                | awk -F '\t' '
                    $1 == "A" && NF >= 2 { if (!active[$2]) { active[$2] = ++seq; path[seq] = $2 } }
                    $1 == "D" && NF >= 2 { if (active[$2]) { delete path[active[$2]]; delete active[$2] } }
                    END { for (i = 1; i <= seq; i++) if (i in path) print path[i] }
                  ' \
                | while IFS= read -r f; do [ -f "$f" ] && printf '%s\n' "$f"; done
            )
            if [ "${#FRAGS[@]}" -eq 0 ]; then
              exit 0
            fi
            set +e
            gateadapt ledger merge --ledger eval/ledger.jsonl --delete-merged "${FRAGS[@]}"
            rc=$?
            set -e
            # Persist any accepted ledger updates and delete merged fragments even
            # on mixed merge/refusal (rc=1); refused fragments remain in eval/ledger.d/.
            git config user.name "gateadapt[bot]"
            git config user.email "gateadapt[bot]@users.noreply.github.com"
            git add eval/ledger.jsonl eval/ledger.d/
            if git diff --cached --quiet; then
              exit $rc
            fi
            git commit -m "gateadapt: merge ledger fragments [skip ci]"
            if git push origin HEAD:refs/heads/main; then
              exit $rc
            fi
            echo "Non-fast-forward push conflict (attempt $attempt/5); reloading origin/main and retrying..." >&2
          done
          echo "::error::Failed to push ledger merge after 5 attempts" >&2
          exit 1
```

Notes that matter in CI.

- **PR jobs are read-only and provisional.** Two open PRs both read `main`'s
  `eval/ledger.jsonl` snapshot and see the same remaining family alpha. PR
  verdicts are labeled `PROVISIONAL` in text, JSON, and Markdown comments.
  Fragments are keyed by **PR number + mutation ID** (not commit SHA, which
  changes on rebase/force-push), and `gateadapt ledger merge` on `main`
  replays explicit fragment paths in merge order under a file lock — refusing
  any fragment whose spend no longer fits (`exit 1`).
- **`compare` vs `admit` ledger scope.** `gateadapt compare` loads prior
  family alpha budgets from `--ledger` to enforce multiplicity across PRs,
  but intentionally clears `committed` and `deferred` because offline two-arm
  files only carry scores for the current `(baseline, candidate)` pair and
  cannot re-measure stacked 4-arm combinations against earlier revisions.
- **The episode cache is the budget.** Persist it between runs
  (`actions/cache` above) or every retry pays full price again. Caches
  are namespaced by task, config, ambient client params (model,
  temperature, seed) and a hash of the agent's code, so key rotation and
  agent edits are safe. If your agent spans several files, pass the rest
  with `--code harness/` so edits there count too.
- **`admit` is resumable (including after `--budget-usd`).** Kill it
  mid-measure or hit `--budget-usd` (exit `4`) and completed episodes are
  flushed to `--cache`; the next run measures only what is missing.
- **Stacking needs the ledger.** The committed set and pool budgets are
  loaded from `ledger.jsonl` on `admit`, so later mutations measure on
  top of earlier committed ones.
- **Abstain is unknown, not passed.** It exits 3, so a pipeline can tell
  it apart from a commit. The recipe above turns it into a warning; pass
  `--abstain-ok` to exit 0 instead. Wire `--reserve` for G2 synthesis if
  you want abstains to try resolving themselves before giving up.
- Exit semantics are `0` for commit / scope-correct, `1` for reject (or
  refused fragment merge), `2` for bad input, `3` for abstain, and `4` when
  your agent's `run()` fails or hits `--budget-usd`. A crash never exits `1`,
  so it can't pass for a reject.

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

Subsequent `admit` calls measure each candidate **stacked on the
committed harness**. The base arm is the current admitted state, so a
second commit must beat the first, not the unmutated origin.

`gateadapt status --ledger ledger.jsonl` prints the same lifecycle map
from the command line (`--json` for machines): every artifact the ledger
knows, its state, and the details (partner for conditional commits,
retry count for deferred). States are `committed`, `conditional`,
`deferred`, `expired`, `revoked`, `rejected`, `unknown` — live
membership wins over history, so a revoked-then-recommitted artifact
reads `committed`, and every `Decision.detail["state_after"]` carries
the post-verdict state.

## Inputs

**tasks (JSONL).** One object per line; `id` required, `tags` is the
scope feature surface, and everything else is passed through to `run` as
`task.data`.

```jsonl
{"id": "t-001", "tags": {"type": "refusal", "domain": "acme"}, "question": "...", "p": 0.52}
```

**mutation (YAML/JSON).**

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

**scope DSL.** Deterministic, no model inside.

```
all
tags.type == "refusal"
and(tags.domain == "acme", or(tags.kind == "lookup", num_docs >= 4))
not(tags.needs_refusal == true)
tags.difficulty in ["easy", "medium"]
```

## What's inside (v0.8)

- **Multi-trial case-clustered statistics (`--trials k`).** Keeps the task as
  the paired unit (`n = len(tasks)`, never `sum(k_i)`). Multi-trial superiority
  uses an exact sign-flip permutation test on per-task mean diffs with a
  level-matched inversion CI; multi-trial non-inferiority uses Maurer-Pontil
  empirical Bernstein on per-task means. Power hints count tasks, and unbiased
  `pass@k` / `pass^k` (`--pass-k`) are reported strictly for information on
  paired binary eligible tasks.
- **Hard pre-dispatch spend cap (`--budget-usd`).** Thread-safe pre-dispatch
  reservation across `--workers N`, with cache flushing and exit `4` on stop so
  reruns resume without paying twice. Supports provider pricing on `ChatClient`
  (`input_cost_per_1m`, `output_cost_per_1m`, `cost_per_call_usd`,
  `model_pricing`) and explicit `--max-call-cost-usd` / `--max-generate-cost-usd`
  ceilings for custom runners and generators.
- **Cross-PR read-only ledger workflow.** `--ledger-read-only`,
  `--fragment-dir`, and `--pr-number` emit deterministic PR-keyed provisional
  fragments (`pr-<N>-<mutation>-<hash>.json`) without mutating `ledger.jsonl`,
  and `gateadapt ledger merge` replays them on `main` in merge order, refusing
  any fragment whose family alpha spend no longer fits.

- **G0.** Schema/scope validation, kind rules (stateful kinds must be
  global), held-out ID leakage. Rejects before a single episode runs.
- **Decks.** Task ids must be unique within each deck, and dev, probe,
  audit and reserve must not share ids. The gate raises `ValueError`
  otherwise. A repeated id would count one lucky draw many times, and a
  shared id would let the probe re-test the dev gain. Generated items
  whose id is already known are dropped.
- **G1.** Paired measurement on the declared region only. Binary scores
  decide by exact McNemar (the sign test on discordant pairs), which
  holds its nominal size at any panel size. Continuous scores use the
  paired z-test, falling back to the sign test below 8 discordant pairs.
  Every measured verdict carries a confidence interval at the level of
  the look that decided (95% at the nominal .05 dev look, 97.5% at a
  quarter-share synthesis look), built from the statistic that decided:
  the exact Clopper-Pearson inversion for sign-test decisions, the normal
  inversion on the same standard error for z-test decisions. It excludes
  zero exactly when the test rejects. A verdict that measured nothing,
  like an exhausted family budget, carries no interval.
  The pre-COMMIT **transfer probe** on fresh items rejects on significant
  harm, or when the probe keeps significantly less than half of the dev
  gain (`no_transfer`). The heterogeneity scan narrows a commit to a
  subregion (`SCOPE-CORRECTED COMMIT`) only when inside beats outside
  significantly, Bonferroni-corrected over the candidates.
  `ABSTAIN` reports how much more evidence is needed.
- **G2, direction-blind synthesis.** When the dev look can't resolve, the
  gate draws fresh items inside the discordant region. It sees only the
  scope predicate, never the mutation payload or which direction it
  moved. Each round's second half joins a cumulative test pool measured
  at its own alpha; a decisive round returns COMMIT/REJECT, three
  unresolved rounds return `ABSTAIN_WITH_RECORD`. The dev deck absorbs
  the fresh items (it is the only deck allowed to grow).
- **Family look budget.** One wealth pool per mutation *family*
  (`--wealth`, `--looks`); mutations without a declared `family:` each
  get their own pool, so cross-mutation control exists only where you
  declare it. The dev measurement is look 1, synthesis rounds are the
  rest, each priced at `wealth/looks`. Decided looks refund their share;
  unresolved looks forfeit it, so a family that churns inconclusively
  drains its own budget without taxing the gate. Pool state persists in
  the ledger, so a drained family stays drained across processes. This is
  not alpha-investing or SAFFRON. Its guarantee is the bound in
  "Assumptions and limits".
- **G3, lifecycle.** After every commit, the pairwise interaction probe
  runs on the fresh deck with four arms per item (base, partner, solo,
  joint) at one draw slot, with the partner's own marginal subtracted.
  Joint gains become interaction detections; pairs whose joint falls
  below the additive expectation the score ceiling permits (real
  cancellation, not saturation; `conflict_min` sets the shortfall that
  convicts, default 0.15) get both members revoked. Abstained artifacts sit on a **deferred queue**, and
  each new commit re-measures them conditionally on committed partners
  (≥min_n overlap), where a real conditional gain promotes them at no
  budget cost. A mutation can declare `partner: <id>`; if the partner
  leaves the committed set, the orphan check revokes the dependent.
  `gate.advance_epoch(dev, probe)` is the drift boundary. Decks swap,
  every commit re-audits on the new probe reserve, measured harm revokes,
  and starved regions keep but record.
- **Lifecycle (re-audit).** `gate.audit()` / `gateadapt audit`
  re-measures each committed mutation's marginal effect under the
  admission policy (`mode`, `margin`, `guardrails`) stored in the ledger
  for that artifact (falling back to the current `Gate` policy with a
  warning for older ledger entries) and the current audit `alpha`/`min_n`.
  In superiority mode it revokes only significant harm (mean loss at
  least 0.01 with `p < alpha`); in non-inferiority mode it revokes when
  the lower bound falls below `-margin` (failure to re-certify) or any
  guardrail breaks.
- **Episode cache.** `run` results keyed by (run-name, task, config), where
  the run-name carries a hash of the agent's code; the paired slot design
  makes repeat measurements free and deterministic. Generated G2 batches
  and the G3 lifecycle probe's episodes are cached as well.
- **ledger.jsonl.** Append-only verdict/revoke log; `committed_from_ledger`
  rebuilds the live committed set and `lifecycle_from_ledger` the rest of
  the lifecycle (deferred queue, promoted partners, interactions,
  revocations, rejections), so `gate.artifact_state` and
  `gateadapt status` answer across processes.
- **Live substrate.** `gateadapt.live.live_run` adapts any chat client to
  the `run(task, config)` contract. `gateadapt.llm.ChatClient` is a stdlib
  OpenAI-compatible client with token-bucket rate limiting (hard-capped
  below the provider's 40 rpm tier), transient-retry with per-status
  semantics, and per-call config overrides, so a mutation
  `patch: {model: X}` measures a model swap through the same gate.
  Scorers are `exact_match`, `contains`, `predicate`, and `llm_judge`;
  `llm_generate` mints synthesis items under the same direction-blind
  contract.
- **`gateadapt compare` and `--cmd`.** Offline paired gating for
  pre-recorded eval outputs (JSONL, CSV, Inspect AI `.eval`/`.json`,
  promptfoo JSON/JSONL, Harbor job directories/`result.json`, and CTRF)
  plus an external-command runner (`--cmd`) for non-Python agents.
- **CI product layer.** `--json`, `--json-out PATH`, `--markdown`,
  `--junit PATH`, and `--summary-file PATH` outputs across `admit`,
  `compare`, `sequence`, and `audit` (Python `print()` stdout isolated
  in machine modes; use `--json-out` for native/subprocess output);
  deterministic `--workers N` execution for deterministic, thread-safe
  runners with thread-safe single-process caching; and a reusable GitHub
  Action (`action.yml`) with sticky PR comments and job summaries.
- **Non-inferiority and guardrails.** `--mode non-inferior --margin M`
  (exact Clopper-Pearson on zero-win/zero-loss binary panels, guarded
  Tango score interval on mixed binary panels, and Maurer-Pontil
  empirical Bernstein on continuous bounded panels in `[-1, 1]`, with
  exact CI/p-value inversion and veto-only transfer probes), plus paired
  `cost_usd`, `p95_latency_ms` (complete nonnegative telemetry required
  on both arms), and runner-reported `--zero-tolerance` safety
  guardrails across offline logs and live runners.
- **`gateadapt power`.** In-scope task-count estimate for a given effect.
- **`gateadapt replay`.** Zero-compute AutoHarness history replay on
  bundled panels.

## Exit codes

| code | meaning |
|---|---|
| `0` | commit / scope-corrected (and abstain with `--abstain-ok`) |
| `1` | reject |
| `2` | bad input: a missing or unparseable file, a bad scope, duplicate or shared task ids, mismatched `compare` task sets, a corrupt cache or ledger, or a ledger path that doesn't exist for `status` / `audit` |
| `3` | abstain, not enough evidence |
| `4` | your agent failed: `run()` or `--cmd` failed, returned a score outside [0, 1], its module failed to import, or `generate()` raised |

Errors print one line, `gateadapt: error: ...`, with no traceback; set
`GATEADAPT_DEBUG=1` to see it. `sequence` reports where each artifact
ended, so a promoted abstain counts as passed and a revoked commit as
failed. `gateadapt --version` prints the installed version.

## Honesty notes

- The scope is executable and decides the measurement region, so a
  mutation cannot claim the world and prove a corner.
- Probe items are fresh, and the gate refuses decks that share ids. A
  change that memorizes dev-task IDs scores nothing on the probe, and the
  transfer test rejects it even though its dev numbers look great.
- Synthesis is direction-blind. The item generator sees the discordant
  region's predicate, never the payload or whether the diff ran positive,
  so G2 cannot be gamed by telling the forge what to mint.
- The ledger keeps abstains and rejections alongside commits. The audit
  trail is the claim.
- Live calls are metered by a token bucket inside the client, not by
  hoped-for timing. `max_rpm` is a hard ceiling, and episodes are
  cache-keyed so a measurement never silently re-bills the provider.
- CLI `admit`/`sequence` rebuild the committed set from the ledger before
  measuring, so later mutations are evaluated stacked on the committed
  harness, matching the semantics the ledger claims.

## Assumptions and limits

- **`run` must return scores in [0, 1].** `RunSurface.draw` raises
  `AgentError` otherwise. The interaction shortfall caps the additive
  expectation at 1.0, and the harm floor (`0.01`) is absolute, so
  a scorer returning raw counts would produce silent nonsense.
- **`conflict_min = 0.15` is tuned on fixtures.** It sits between
  saturation residual (~0.10 in the demo worlds) and real cancellation
  (~0.22). It is a `Gate` constructor parameter; retune it for your
  scorer's noise.
- **`gateadapt power` is conservative.** It uses independent-arm
  variance, while the gate's paired design usually needs fewer items than
  the estimate prints.
- **Small decks have honest but limited power.** The exact test does not
  borrow certainty, so certification is hard at small scales. In seeded
  simulations at the default scale (48 dev, 48 probe, a 144-item
  reserve), a uniform +0.20 gain is admitted about half the time, +0.10
  about one time in ten, +0.05 about one time in thirty. These rates are
  pinned in the test suite in both directions. Small effects need big
  decks, and the abstain hint tells you how big.
- **The pool's error bound.** Each look is priced at α = wealth/looks and
  refunded on decision, so spent wealth equals α times the number of
  unresolved looks, capped at `looks`. A null look decides with
  probability at most α. If D is a family's count of false decisions,
  E[D] ≤ α(looks + E[D]), which gives E[D] ≤ looks·α/(1−α). With the
  defaults (wealth 0.10, looks 4, α 0.025) that is ≈ 0.103, so the
  per-family error rate stays under ~0.10 by Markov's inequality. The
  bound needs three things: each look's p-value valid conditional on the
  past, the pool actually shared (`family:` declared — unfamilied
  mutations spend alone and bound only themselves), and mutations not
  proposed adaptively from dev outcomes. A self-modifying loop does
  exactly that last part; the frozen probe and audit decks are the
  defense.
- **Concurrent jobs on one ledger.** Each look's budget spend is a
  transaction under a ledger lock (a `ledger.jsonl.lock` file next to
  it), so concurrent admits can't overspend a family; eight racing
  processes are pinned in the test suite. Two concurrent admits still
  each measure against the committed set they loaded at start, so they
  don't stack on each other; serialize admits if stacking matters.
- **One writer per episode cache.** Cache saves are atomic, so a kill
  mid-write never corrupts the file, but two processes saving the same
  cache keep only the last writer's new episodes. Nothing wrong gets
  measured; the dropped episodes are paid for again on the next run.
- **`--draws N` is a slot pool, not draws per item.** Each item's pair is
  measured at one of N slots (the four-arm lifecycle probe likewise), so
  draws decorrelate episode noise across items rather than averaging it
  within one.
