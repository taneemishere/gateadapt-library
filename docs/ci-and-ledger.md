# CI integration and cross-PR ledger workflows

## Drop-in GitHub Action

The repo ships a composite GitHub Action (`action.yml`) that runs `compare` (on pre-recorded eval outputs) or `admit` (live runner). In `compare` mode, your workflow must generate both a trusted baseline and a candidate on the same task set (or download a pinned baseline artifact); the Action compares existing files and does not run your eval harness itself.

It writes the Markdown verdict table to `$GITHUB_STEP_SUMMARY`, posts and updates one sticky PR comment on pull request events (when `pull-requests: write` is available; ordinary fork PRs may only receive a job summary), optionally writes JUnit XML to `junit-path` (add `actions/upload-artifact` if you want to keep it), and maps `ABSTAIN` (exit `3`) to a warning unless `fail-on-abstain` is `"true"`. Set `comment-id` to separate comments when a PR runs multiple gates.

```yaml
name: Eval Gate
on:
  pull_request:

permissions:
  contents: read
  pull-requests: write

jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Run your evals
        run: |
          # Export base.json and cand.json on the same task set (Inspect JSON,
          # promptfoo JSON, Harbor job dirs, pytest-json-ctrf, JSONL, or CSV).
          # Allow ordinary test-failure exits while preserving runner crashes.
          ./run_evals.sh
      - uses: taneemishere/gateadapt-library@v0.10.0
        with:
          mode: compare
          format: inspect
          baseline: base.json
          candidate: cand.json
          pass-k: "3"
          junit-path: gateadapt-junit.xml
          fail-on-abstain: "false"
```

Leaving `version` unset installs the bundled GateAdapt package matching the Action ref (set `version` to `"0.8.2"` to pin a specific PyPI release). To test unreleased source, install GateAdapt from your checkout in the same Python environment the Action uses, then set `version` to `skip` and use a matching Action ref.

Action inputs also cover multi-trial `admit` (`trials`, `workers`, `budget-usd`, `max-call-cost-usd`), non-inferiority and guardrails (`test-mode`, `margin`, `max-cost`, `max-cost-increase-pct`, `max-p95-latency-ms`, `max-latency-increase-pct`, `zero-tolerance`), multi-trial reporting (`pass-k` in `compare` mode), and cross-PR read-only ledger fragments (`ledger`, `ledger-read-only`, `fragment-dir`, `write-fragment`, `pr-number`). See [`action.yml`](../action.yml) for every input.

## Machine outputs and parallel execution

`admit`, `compare`, `sequence`, and `audit` all support `--json`, `--json-out PATH`, `--markdown`, `--junit PATH`, and `--summary-file PATH`.

- `--json` and `--markdown` are alternative stdout formats, while file flags (`--json-out`, `--junit`, `--summary-file`) can coexist. Each file flag overwrites its target path when emitted.
- In `--json` or `--markdown` mode, Python `sys.stdout` output from a live runner is routed to stderr so stdout stays parseable. Subprocesses or direct OS file-descriptor writes are not captured by Python stdout redirection, so use `--json-out PATH` when a runner spawns child processes.
- On live runs (`admit`, `sequence`, `audit`), pass `--workers N` to evaluate tasks concurrently across threads while keeping deterministic slot assignment and thread-safe single-process caching and rate limiting (assuming a deterministic, thread-safe runner).

## Cross-PR read-only ledger workflow

`admit` exits `0` on commit or scope-correct, `1` on reject, and `3` on abstain. In a harness repo, the PR workflow renders the proposed harness edit as a mutation YAML (where `patch` holds the effective config diff) and runs the measurement. Note that this repo's own `.github/workflows/gateadapt.yml` smoke-tests toy admission outcomes; the full PR fragment publish and `main` merge workflows below are reference templates that require write permissions, trusted maintainer credentials, same-repo guards, and matching branch rules. Fork PRs may not receive live secrets and do not publish PR-branch fragments.

`--run` and `--cmd` execute repo code. Always run them on `pull_request`, never on `pull_request_target` with secrets or write credentials on an untrusted checkout.

### Pull request job (read-only snapshot and fragment publish)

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
          # abstain (3) is unknown; surface it without failing the build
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
          # and push with an exact HEAD_SHA lease so moves, rewinds, and deletes
          # after the check are rejected atomically.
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
            git -C /tmp/pr-head push --force-with-lease="refs/heads/${HEAD_REF}:${HEAD_SHA}" origin "HEAD:refs/heads/${HEAD_REF}"
          fi
```

### Main merge-order replay job (`push` to `main`)

On `push` to `main` (with full history fetched), serialize replay with `concurrency` and retry against the latest `origin/main` up to five times if `git push` fails (for example on a non-fast-forward conflict). The script collects all pending files in `eval/ledger.d/*.json` in original first-parent merge priority by tracking `A` and `D` transitions along `--reverse --first-parent --no-renames`. Refreshing a pending fragment replays its current contents without moving it behind later PRs, while deleting and re-adding a fragment assigns the new introduction position. Accepted ledger updates and deletions of merged fragments are committed even when a later fragment is refused, and the job exits non-zero so refused fragments remain visible in `eval/ledger.d/`. If branch protection blocks direct `GITHUB_TOKEN` pushes to `main`, pass a GitHub App token or bot PAT with bypass permission to `actions/checkout` (such as `secrets.LEDGER_BOT_TOKEN`).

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
          # explicit deletion + reintroduction takes the new position). Retry push
          # failures up to 5 times so concurrent pushes do not strand fragments.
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
            echo "Push failed (attempt $attempt/5); reloading origin/main and retrying..." >&2
          done
          echo "::error::Failed to push ledger merge after 5 attempts" >&2
          exit 1
```

## Notes that matter in CI

- **PR jobs are read-only and provisional.** Two open PRs both read `main`'s `eval/ledger.jsonl` snapshot and see the same remaining family alpha. PR verdicts are labeled `PROVISIONAL` in text, JSON, and Markdown comments. Fragments are keyed by PR number and mutation ID (not commit SHA, which changes on rebase or force-push), and `gateadapt ledger merge` on `main` replays explicit fragment paths in merge order under a file lock, refusing any fragment whose spend no longer fits (`exit 1`). Look spending in concurrent direct ledger writes is validated under lock when publishing, not reserved before evaluation, so racing processes can duplicate evaluation work and the loser may abstain at publish.
- **`compare` vs `admit` ledger scope.** `gateadapt compare` loads prior family alpha budgets from `--ledger` to enforce multiplicity across PRs, but clears `committed` and `deferred` because offline two-arm files only hold scores for the current `(baseline, candidate)` pair and cannot re-measure stacked 4-arm combinations against earlier revisions.
- **The episode cache is the budget.** Persist it between runs (`actions/cache` above) or every retry pays full price again. Caches are namespaced by task, config, draw slot, ambient client params (model, temperature, seed), and a hash of the agent's code, so key rotation and agent edits are safe. If your agent spans several files, pass the rest with `--code harness/` so edits there count too.
- **Cache reuse and controlled budget stops.** Reuse an existing `--cache` to skip already saved episodes. Controlled `--budget-usd` stops (exit `4`) flush completed episodes before exiting and roll back the current admission's buffered alpha. Killing a process mid-flight with a signal like `SIGTERM` can lose episodes completed since the last flush.
- **Stacking needs the ledger.** The committed set and pool budgets are loaded from `ledger.jsonl` on `admit`, so later mutations measure on top of earlier committed ones.
- **Abstain is unknown, not passed.** It exits `3`, so a pipeline can tell it apart from a commit. The workflow above turns it into a warning; pass `--abstain-ok` to exit `0` instead. Wire `--reserve` for G2 synthesis if you want abstains to try resolving themselves before giving up.
- **Crash isolation.** Handled exit codes are `0` for commit or scope-correct, `1` for reject (or refused fragment merge / audit revocation), `2` for handled bad input, `3` for abstain, and `4` when a runner fails or hits `--budget-usd`. Unexpected exceptions are not guaranteed to follow this table, and any non-empty `GATEADAPT_DEBUG` re-raises tracebacks.
