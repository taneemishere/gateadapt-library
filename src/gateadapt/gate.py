"""Gate: measurement-gated admission of harness mutations.

    gate = Gate(run=my_agent, dev=load_tasks("dev.jsonl"),
                probe=load_tasks("probe.jsonl"), audit=load_tasks("audit.jsonl"))
    v = gate.admit(config, Mutation(id="prune", kind="retrieval_rule",
                                    patch={"retrieval.min_score": 0.35},
                                    scope='tags.type == "refusal"'))
    v.verdict  # COMMIT | REJECT | ABSTAIN_WITH_RECORD | SCOPE_CORRECT

Pipeline (G0 + G1):
  G0  schema + scope validity + held-out ID leakage
  G1  paired base-vs-mutated runs on the DECLARED region only; exact McNemar
      (binary) or sign-flip permutation test (continuous/multi-trial) on the
      paired diff; COMMIT/REJECT on significance; a pre-COMMIT transfer
      probe on the fresh probe deck; a heterogeneity/scope-correction scan
      that can narrow a commit to the subregion that actually carries the
      effect; and honest ABSTAIN_WITH_RECORD (with a task-count estimate)
      when the deck is underpowered.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from .cache import EpisodeCache
from .decks import Deck, DeckRole, check_disjoint, check_unique_ids
from .errors import AgentError, InputError
from .guardrails import Guardrails, evaluate_guardrails
from .ledger import (
    NON_DEFERABLE_REASONS,
    _append,
    append_event,
    build_fragment,
    check_panel_overlap,
    committed_from_ledger,
    ledger_lock,
    lifecycle_from_ledger,
    panel_fingerprint,
    policies_from_ledger,
    pools_from_ledger,
    read_ledger,
    rebuild_fdr_pool,
    validate_and_apply_fdr_steps,
)
from .models import (
    STATELESS_KINDS,
    ArtifactKind,
    Decision,
    FeatureSpec,
    LifecycleState,
    Mutation,
    Task,
    Verdict,
)
from .multiplicity import ELOND, SAFFRON, AlphaPool, OnlineFDRPool
from .mutation import apply_mutation, effective_config
from .scope import evaluate, infer_spec, to_jsonable, validate
from .stats import (
    MIN_NI_MARGIN,
    ConditionalResult,
    PairedResult,
    below_target_p,
    betting_inferiority_e,
    betting_ni_e,
    betting_superiority_e,
    eval_conditional,
    eval_pair,
    eval_pair_trials,
    fisher_p,
    gap_p,
    inferiority_p,
    non_inferiority_feasibility,
    non_inferiority_needed,
    non_inferiority_p,
    parse_bounds,
    sign_needed,
    sign_test_p,
    tasks_needed,
)
from .surface import RunSurface, default_run_name

_EPS = 1e-6
_HARM_FLOOR = 0.01
# the transfer probe expects fresh items to keep at least this share of the
# dev gain; the dev estimate is winner's-curse inflated, so not all of it
_TRANSFER_RETENTION = 0.5
_SIGN_TAIL = 0.20
_CONCENTRATION_FLOOR = 0.10
_MAX_DEFERRED_RETRIES = 4


def _looks_leaked(value: Any, ids: set[str]) -> bool:
    """Recursive token hunt: does this payload mention any dev item id?
    Boundary-matched, an id like 'a' must not reject every payload."""
    if isinstance(value, str):
        return any(
            re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", value) is not None
            for i in ids
        )
    if isinstance(value, dict):
        return any(_looks_leaked(v, ids) for v in value.values())
    if isinstance(value, list | tuple):
        return any(_looks_leaked(v, ids) for v in value)
    return False


def g0_check(mutation: Mutation, spec: FeatureSpec, dev_ids: set[str]) -> list[str]:
    """Structural gate: schema, scope validity, leakage, kind rules."""
    violations: list[str] = []
    try:
        kind = mutation.kind_enum
    except ValueError:
        kind = ArtifactKind.PROMPT_PATCH
        violations.append(f"unknown artifact kind {mutation.kind!r}")
    if mutation.scope_fn is None:
        violations.extend(validate(mutation.scope_ast, spec))
    elif kind not in STATELESS_KINDS:
        violations.append(
            "stateful kinds must declare scope 'all'; a callable scope is not checkable"
        )
    if kind not in STATELESS_KINDS and mutation.scope_ast is not None and mutation.scope_ast != ("all",):
        violations.append(f"{kind.value} must declare scope 'all'")
    if _looks_leaked(mutation.payload, dev_ids):
        violations.append("payload leaks held-out item ids")
    if _looks_leaked(mutation.patch or {}, dev_ids):
        violations.append("patch leaks held-out item ids")
    if not mutation.patch and mutation.apply is None:
        violations.append("mutation has no patch or apply, nothing to admit")
    return violations


def _flipped_summary(measure: PairedResult, limit: int = 10) -> dict[str, list[str]]:
    """Up to `limit` largest-magnitude winning and losing task ids for CI reports."""
    wins = sorted(
        (r for r in measure.per_item if r["diff"] > 0),
        key=lambda r: (-r["diff"], r["id"]),
    )
    losses = sorted(
        (r for r in measure.per_item if r["diff"] < 0),
        key=lambda r: (r["diff"], r["id"]),
    )
    out: dict[str, list[str]] = {}
    if wins:
        out["wins"] = [str(r["id"]) for r in wins[:limit]]
    if losses:
        out["losses"] = [str(r["id"]) for r in losses[:limit]]
    return out


def _harm(measure: PairedResult, alpha: float) -> bool:
    """Harm rule shared by the transfer probe and re-audit: a mean loss past
    _HARM_FLOOR that is also significant at `alpha` (the same p the gate
    admits with, sign test at small counts). A noisy dip on a healthy
    change is not evidence of harm and must not revoke it."""
    return measure.diff <= -_HARM_FLOOR and measure.p < alpha


class Gate:
    def __init__(
        self,
        run: Callable[[Task, dict], float],
        dev: list[Task] | Deck,
        probe: list[Task] | Deck | None = None,
        audit: list[Task] | Deck | None = None,
        reserve: list[Task] | None = None,
        generate: Callable[[Callable[[Task], bool], int, random.Random], list[Task]] | None = None,
        draws: int = 3,
        alpha: float = 0.05,
        wealth: float | None = None,
        looks: int = 4,
        items_per_round: int = 24,
        refund_decided: bool = True,
        pairwise_min_gain: float = 0.05,
        conflict_min: float = 0.15,
        min_n: int = 8,
        seed: int = 0,
        cache_path: str | None = None,
        ledger_path: str | None = None,
        name: str | None = None,
        spec: FeatureSpec | None = None,
        workers: int = 1,
        mode: str = "superiority",
        margin: float | None = None,
        guardrails: Guardrails | None = None,
        trials: int = 1,
        budget_usd: float | None = None,
        max_call_cost_usd: float | None = None,
        max_generate_cost_usd: float | None = None,
        task_trials: Mapping[str, int] | None = None,
        pass_k: int | None = None,
        ledger_read_only: bool = False,
        multiplicity: str = "alpha_pool",
        strict_panel_disjoint: bool = False,
        bounds: tuple[float, float] | None = None,
        _scores_pre_normalized: bool = False,
    ):
        if int(workers) < 1:
            raise InputError(f"workers must be >= 1, got {workers}")
        if int(trials) < 1:
            raise InputError(f"trials must be >= 1, got {trials}")
        norm_mode = str(mode).strip().lower().replace("-", "_")
        if norm_mode not in ("superiority", "non_inferior"):
            raise InputError(
                f"unknown mode {mode!r}; expected 'superiority' or 'non-inferior'"
            )
        norm_mult = str(multiplicity).strip().lower().replace("-", "_")
        if norm_mult == "addis":
            raise InputError(
                "multiplicity='addis' is not supported in Gate because ADDIS requires "
                "null p-values to be conditionally super-uniform given P <= tau < 1, "
                "which discrete sign/permutation tests do not satisfy; use "
                "multiplicity='saffron' (online FDR for independent panels), "
                "'e_lond' (online FDR under arbitrary dependence), or 'alpha_pool'"
            )
        if norm_mult not in ("alpha_pool", "saffron", "e_lond"):
            raise InputError(
                f"unknown multiplicity {multiplicity!r}; "
                "expected 'alpha_pool', 'saffron', or 'e_lond'"
            )
        if norm_mult in ("saffron", "e_lond") and (generate is not None or reserve is not None):
            raise InputError(
                f"multiplicity={norm_mult!r} cannot be combined with cumulative synthesis "
                "(--generate / --reserve), which reuses observations across rounds; "
                "use multiplicity='alpha_pool' for multi-round synthesis"
            )
        self.multiplicity = norm_mult
        self.strict_panel_disjoint = bool(strict_panel_disjoint)
        self.bounds: tuple[float, float] | None = (
            parse_bounds(bounds) if bounds is not None else None
        )
        self._bounds_span: float = (
            (self.bounds[1] - self.bounds[0]) if self.bounds is not None else 1.0
        )
        self._scores_pre_normalized: bool = bool(_scores_pre_normalized)
        if margin is None:
            margin_f = 0.02
        else:
            if isinstance(margin, bool):
                raise InputError(
                    f"non-inferiority margin must be a number in [{MIN_NI_MARGIN:g}, 1), got {margin!r}"
                )
            try:
                margin_f = float(margin)
            except (TypeError, ValueError) as e:
                raise InputError(
                    f"non-inferiority margin must be a number in [{MIN_NI_MARGIN:g}, 1), got {margin!r}"
                ) from e
            if self.bounds is not None and not self._scores_pre_normalized:
                margin_f = margin_f / self._bounds_span
        if norm_mode == "non_inferior" and (
            not math.isfinite(margin_f) or not (MIN_NI_MARGIN <= margin_f < 1.0)
        ):
            span_hi = self._bounds_span if (self.bounds is not None and not self._scores_pre_normalized) else 1.0
            raise InputError(
                f"non-inferiority margin must be in [{MIN_NI_MARGIN * span_hi:g}, {span_hi:g}), got {margin!r}"
            )
        self.workers = int(workers)
        self.trials = int(trials)
        if pass_k is not None and int(pass_k) < 1:
            raise InputError(f"pass_k must be >= 1, got {pass_k}")
        self.pass_k: int | None = int(pass_k) if pass_k is not None else None
        self.budget_usd = budget_usd
        self.max_call_cost_usd = max_call_cost_usd
        if max_generate_cost_usd is not None:
            if isinstance(max_generate_cost_usd, bool):
                raise InputError(
                    f"max_generate_cost_usd must be a finite number >= 0, got {max_generate_cost_usd!r}"
                )
            try:
                mgf = float(max_generate_cost_usd)
            except (TypeError, ValueError) as e:
                raise InputError(
                    f"max_generate_cost_usd must be a finite number >= 0, got {max_generate_cost_usd!r}"
                ) from e
            if not math.isfinite(mgf) or mgf < 0.0:
                raise InputError(
                    f"max_generate_cost_usd must be a finite number >= 0, got {max_generate_cost_usd!r}"
                )
            max_generate_cost_usd = mgf
        if (
            budget_usd is not None
            and budget_usd > 0.0
            and generate is not None
            and not getattr(generate, "_gateadapt_provider_budgeted", False)
            and max_generate_cost_usd is None
        ):
            raise InputError(
                "budget_usd with a custom generate() callback requires max_generate_cost_usd "
                "(or use llm_generate() with a priced ChatClient) to enforce a hard pre-dispatch cap"
            )
        self.max_generate_cost_usd = max_generate_cost_usd
        self._task_trials: dict[str, int] = (
            {str(k): max(1, int(v)) for k, v in task_trials.items()} if task_trials else {}
        )
        self.mode = norm_mode
        self.margin = margin_f
        self.guardrails = guardrails
        self.dev = dev if isinstance(dev, Deck) else Deck(DeckRole.DEV, list(dev))
        self.probe = (
            probe if isinstance(probe, Deck) or probe is None else Deck(DeckRole.PROBE, list(probe))
        )
        self.audit_deck = (
            audit if isinstance(audit, Deck) or audit is None else Deck(DeckRole.AUDIT, list(audit))
        )
        self._reserve = list(reserve) if reserve is not None else None
        self._generate = generate
        self._check_decks()
        all_items = list(self.dev.items)
        for d in (self.probe, self.audit_deck):
            if d:
                all_items += d.items
        if self._reserve:
            all_items += self._reserve
        self.spec = spec or infer_spec(all_items)
        self.alpha = alpha
        # the family budget, where each of `looks` looks tests at wealth/looks,
        # the dev measurement is look 1, synthesis rounds are the rest
        self.wealth = alpha * 2 if wealth is None else wealth
        self.looks = looks
        self.items_per_round = items_per_round
        self.refund_decided = refund_decided
        self.pairwise_min_gain = pairwise_min_gain
        # revocation is destructive, it needs a bigger bar than detection
        self.conflict_min = conflict_min
        self.min_n = min_n
        self.seed = seed
        self.ledger_path = ledger_path
        self.ledger_read_only = bool(ledger_read_only)
        self.last_fragment: dict[str, Any] | None = None
        self.fragments: list[dict[str, Any]] = []
        max_t = max([self.trials, *self._task_trials.values()])
        self.surface = RunSurface(
            run,
            draws=max(draws, max_t),
            name=name,
            cache=EpisodeCache(cache_path),
            budget_usd=budget_usd,
            max_call_cost_usd=max_call_cost_usd,
            bounds=None if self._scores_pre_normalized else self.bounds,
        )
        # a ledger path is load-bearing: the committed set rebuilds from it,
        # so stacked admission works across processes, not just CLI sessions
        self.committed: list[Mutation] = (
            committed_from_ledger(ledger_path) if ledger_path else []
        )
        self._artifact_policies: dict[str, dict[str, Any]] = (
            policies_from_ledger(ledger_path) if ledger_path else {}
        )
        self._pools: dict[str, AlphaPool | OnlineFDRPool | ELOND] = {}
        self._ledger_fdr_snapshot: list[dict[str, Any]] = []
        self._in_memory_verdicts: list[dict[str, Any]] = []
        if ledger_path:
            if self.multiplicity in ("saffron", "e_lond"):
                # Snapshot raw ledger events and load each family lazily in
                # _pool() so an unrelated family recorded at a different alpha
                # never blocks a new family from running at its own alpha.
                self._ledger_fdr_snapshot = read_ledger(ledger_path)
            else:
                # pool spend/refunds persist too: a family's drained budget must
                # not refill just because a new process started (CI runs per-PR)
                for fam, st in pools_from_ledger(ledger_path).items():
                    pool = self._new_pool()
                    assert isinstance(pool, AlphaPool)
                    pool._spent = st["spent"]
                    pool._look_index = st["looks"]
                    self._pools[fam] = pool
        self._n_decisions = 0
        self._pending_alpha: list[dict[str, Any]] = []
        self._ledger_buffer: list[dict[str, Any]] | None = None
        # G3 lifecycle state. Abstained artifacts wait here for a partner to
        # arrive; promoted ones record the partner they depend on
        self.deferred: list[list] = []  # [Mutation, retries]
        self._deferred_policies: dict[str, dict[str, Any]] = {}
        self.promoted_via: dict[str, str] = {}
        self.interactions: list[str] = []
        self.revoked: list[str] = []
        self._rejected: set[str] = set()
        if ledger_path:
            # lifecycle sets rebuild from the ledger too, so a new process
            # sees the same artifact states the last one left behind
            lc = lifecycle_from_ledger(ledger_path)
            self.deferred = lc["deferred"]
            self._deferred_policies = lc["deferred_policies"]
            self.promoted_via = lc["promoted_via"]
            self.interactions = lc["interactions"]
            self.revoked = lc["revoked"]
            self._rejected = lc["rejected"]
        self._epoch = 0

    def _check_decks(self) -> None:
        decks = {
            "dev": self.dev.items,
            "probe": self.probe.items if self.probe else [],
            "audit": self.audit_deck.items if self.audit_deck else [],
            "reserve": self._reserve or [],
        }
        for label, items in decks.items():
            check_unique_ids(items, f"{label} deck")
        check_disjoint(decks)

    def _known_ids(self) -> set[str]:
        ids = {t.id for t in self.dev.items}
        for d in (self.probe, self.audit_deck):
            if d:
                ids |= {t.id for t in d.items}
        return ids

    def _current_policy(self) -> dict[str, Any]:
        pol: dict[str, Any] = {
            "mode": self.mode,
            "margin": self.margin * self._bounds_span,
            "guardrails": (
                self.guardrails.to_dict()
                if self.guardrails is not None and self.guardrails.active
                else None
            ),
        }
        if self.bounds is not None:
            pol["bounds"] = [self.bounds[0], self.bounds[1]]
        return pol

    def _admit_committed(self, mutation: Mutation) -> None:
        """Append to the committed set, replacing any prior same-id entry.
        The ledger rebuild dedupes by id, so the live set must too."""
        self.committed = [c for c in self.committed if c.id != mutation.id]
        self.committed.append(mutation)
        self._artifact_policies[mutation.id] = self._current_policy()

    def artifact_state(self, artifact_id: str) -> dict[str, Any]:
        """Current lifecycle state of an artifact, derived from the
        collections that hold it: live membership (committed, deferred)
        wins over history (revoked, rejected are records, not removal)."""
        in_set = next((m for m in self.committed if m.id == artifact_id), None)
        if in_set is not None:
            partner = in_set.partner or self.promoted_via.get(artifact_id)
            if partner:
                return {"state": LifecycleState.CONDITIONAL, "partner": partner}
            return {"state": LifecycleState.COMMITTED}
        for m, retries in self.deferred:
            if m.id == artifact_id:
                if retries >= _MAX_DEFERRED_RETRIES:
                    return {"state": LifecycleState.EXPIRED, "retries": retries}
                return {
                    "state": LifecycleState.DEFERRED,
                    "retries": retries,
                    "max_retries": _MAX_DEFERRED_RETRIES,
                }
        if artifact_id in self.revoked:
            return {"state": LifecycleState.REVOKED}
        if artifact_id in self._rejected:
            return {"state": LifecycleState.REJECTED}
        return {"state": LifecycleState.UNKNOWN}

    def artifact_states(self) -> dict[str, dict[str, Any]]:
        """Lifecycle state for every artifact this gate knows about."""
        ids = (
            {m.id for m in self.committed}
            | {m.id for m, _ in self.deferred}
            | set(self.revoked)
            | self._rejected
        )
        return {aid: self.artifact_state(aid) for aid in ids}

    def _new_pool(self) -> AlphaPool | OnlineFDRPool | ELOND:
        if self.multiplicity == "saffron":
            return SAFFRON(alpha=self.alpha)
        if self.multiplicity == "e_lond":
            return ELOND(alpha=self.alpha)
        # without an item source only the dev look can ever run, so it
        # prices at wealth/2 (the nominal alpha) instead of a quarter
        looks = self.looks if (self._generate or self._reserve) else 2
        return AlphaPool(
            wealth=self.wealth, looks=looks, refund_decided=self.refund_decided
        )

    def preflight_families(self, mutations: list[Mutation]) -> None:
        """Validate recorded online-FDR target alpha for every family in a
        planned sequence before running the first admission, so a later family
        mismatch cannot leave earlier sequence writes unreported."""
        if self.multiplicity not in ("saffron", "e_lond"):
            return
        seen: set[str] = set()
        for m in mutations:
            fam = m.family_name
            if fam not in seen:
                seen.add(fam)
                self._pool(m)

    def _pool(self, mutation: Mutation) -> AlphaPool | OnlineFDRPool | ELOND:
        """One multiplicity controller per mutation family."""
        fam = mutation.family_name
        if fam not in self._pools:
            if self.multiplicity in ("saffron", "e_lond") and self._ledger_fdr_snapshot:
                pool, _ = rebuild_fdr_pool(
                    self._ledger_fdr_snapshot, fam, self.multiplicity, self.alpha
                )
                self._pools[fam] = pool
            else:
                self._pools[fam] = self._new_pool()
        return self._pools[fam]

    def _emit_ledger(self, event: dict[str, Any]) -> None:
        if self._ledger_buffer is not None:
            self._ledger_buffer.append(event)
        elif self.ledger_path and not self.ledger_read_only:
            append_event(self.ledger_path, event)

    def _sync_pool_from_ledger(
        self, pool: AlphaPool | OnlineFDRPool | ELOND, family: str
    ) -> None:
        if not self.ledger_path or self.ledger_read_only:
            # In read-only mode, Gate.__init__ already snapshotted the ledger's
            # family pools once; do not overwrite accumulated in-memory spend
            # across mutations in a read-only sequence.
            return
        if isinstance(pool, OnlineFDRPool | ELOND):
            with ledger_lock(self.ledger_path):
                existing = read_ledger(self.ledger_path)
            fresh, _ = rebuild_fdr_pool(existing, family, self.multiplicity, self.alpha)
            pool.restore(fresh.snapshot())
            return
        with ledger_lock(self.ledger_path):
            st = pools_from_ledger(self.ledger_path).get(family)
        if st is not None:
            pool._spent = st["spent"]
            pool._look_index = st["looks"]

    def _reserve_look(self, pool: AlphaPool | OnlineFDRPool | ELOND, family: str) -> float:
        """Allocate and spend the next look in memory and buffer the ledger
        event until the admission reaches a verdict. Invalid runs that raise
        InputError/AgentError roll back without writing look_spend events."""
        if isinstance(pool, OnlineFDRPool | ELOND):
            return pool.peek_alpha()
        alpha = pool.allocate()
        if alpha > 0:
            pool.spend(alpha)
            self._pending_alpha.append(
                {"event": "look_spend", "family": family, "alpha": alpha}
            )
        return alpha

    def _refund(
        self, pool: AlphaPool | OnlineFDRPool | ELOND, family: str, alpha: float
    ) -> None:
        if isinstance(pool, OnlineFDRPool | ELOND):
            return
        pool.refund(alpha)
        if pool.refund_decided:
            self._pending_alpha.append(
                {"event": "look_refund", "family": family, "alpha": alpha}
            )

    def _fdr_commit_p(self, m: PairedResult, p_val: float) -> float:
        """Super-uniform p-value for the commit hypothesis under online FDR.

        In superiority mode, tests H0: true diff <= 0 (negative/flat diffs map
        to p = 1.0, so ADDIS discards harmful PRs at zero wealth cost).
        In non-inferiority mode, maps one-sided p_ni to 2 * p_ni matching the
        two-sided CI threshold `ci[0] > -margin` (< alpha / 2).
        """
        if self.mode == "non_inferior":
            return min(1.0, max(0.0, 2.0 * float(p_val)))
        if m.diff <= 0.0:
            return 1.0
        return min(1.0, max(0.0, float(p_val)))

    def _fdr_commit_e(self, m: PairedResult) -> float:
        """True finite-sample betting e-value for the commit hypothesis under e-LOND."""
        if m.n < self.min_n:
            return 0.0
        if self.mode == "non_inferior":
            return betting_ni_e(m, self.margin)
        if m.diff <= 0.0:
            return 0.0
        return betting_superiority_e(m)

    def _observe_fdr(
        self,
        pool: AlphaPool | OnlineFDRPool | ELOND,
        family: str,
        p_fdr: float,
        *,
        discovered: bool,
        scope_corrected: bool = False,
        detail: dict[str, Any] | None = None,
        e_fdr: float | None = None,
    ) -> None:
        if isinstance(pool, ELOND):
            e_val = 0.0 if e_fdr is None else float(e_fdr)
            alpha_t, is_disc = pool.observe(e_val, discovered=discovered)
            e_thresh = (1.0 / alpha_t) if alpha_t > 0.0 else float("inf")
            ev_e: dict[str, Any] = {
                "event": "fdr_step",
                "family": family,
                "algorithm": "e_lond",
                "target_alpha": self.alpha,
                "alpha": alpha_t,
                "e": e_val if math.isfinite(e_val) else 1e300,
                "e_threshold": round(e_thresh, 6) if math.isfinite(e_thresh) else "inf",
                "discovered": is_disc,
                "step": pool.steps,
                "fdr_hat": round(pool.fdp_hat, 6),
                "discoveries": pool.discoveries,
            }
            if scope_corrected:
                ev_e["scope_corrected"] = True
            self._pending_alpha.append(ev_e)
            if detail is not None:
                detail["multiplicity"] = "e_lond"
                detail["e"] = round(e_val, 6) if math.isfinite(e_val) else "inf"
                detail["e_threshold"] = round(e_thresh, 6) if math.isfinite(e_thresh) else "inf"
                detail["fdr_hat"] = round(pool.fdp_hat, 6)
                detail["fdr_step_index"] = pool.steps
                detail["fdr_step"] = {
                    "algorithm": "e_lond",
                    "target_alpha": self.alpha,
                    "alpha": round(alpha_t, 6),
                    "e": round(e_val, 6) if math.isfinite(e_val) else "inf",
                    "e_threshold": round(e_thresh, 6) if math.isfinite(e_thresh) else "inf",
                    "discovered": is_disc,
                    "step": pool.steps,
                    "fdr_hat": round(pool.fdp_hat, 6),
                    "discoveries": pool.discoveries,
                }
            return
        if not isinstance(pool, OnlineFDRPool):
            return
        alpha_t, is_disc = pool.observe(p_fdr, discovered=discovered)
        p_clamped = min(1.0, max(0.0, float(p_fdr)))
        ev: dict[str, Any] = {
            "event": "fdr_step",
            "family": family,
            "algorithm": self.multiplicity,
            "target_alpha": self.alpha,
            "alpha": alpha_t,
            "p": p_clamped,
            "discovered": is_disc,
            "step": pool.steps,
            "fdr_hat": round(pool.fdp_hat, 6),
            "discoveries": pool.discoveries,
        }
        if scope_corrected:
            ev["scope_corrected"] = True
        self._pending_alpha.append(ev)
        if detail is not None:
            detail["multiplicity"] = self.multiplicity
            detail["fdr_hat"] = round(pool.fdp_hat, 6)
            detail["fdr_step_index"] = pool.steps
            detail["fdr_step"] = {
                "algorithm": self.multiplicity,
                "target_alpha": self.alpha,
                "alpha": round(alpha_t, 6),
                "p": round(p_clamped, 6),
                "discovered": is_disc,
                "step": pool.steps,
                "fdr_hat": round(pool.fdp_hat, 6),
                "discoveries": pool.discoveries,
            }

    # ---- measurement helpers -------------------------------------------------

    def _rng(self, tag: str) -> random.Random:
        return random.Random(f"{self.seed}-{self._n_decisions}-{tag}")

    def _slots_for_task(self, it: Task, rng: random.Random) -> list[int]:
        k_it = self._task_trials.get(it.id, self.trials)
        if self.surface.draws > k_it and not self._task_trials:
            return sorted(rng.sample(range(self.surface.draws), k_it))
        return list(range(k_it))

    def _measure_with_meta(
        self,
        items: list[Task],
        cfg_a: Callable[[Task], dict],
        cfg_b: Callable[[Task], dict],
        rng: random.Random,
    ) -> tuple[PairedResult, list[tuple[str, dict[str, Any], dict[str, Any]]]]:
        # Draw slots synchronously in item order so --workers N gives the
        # exact same slot assignments and verdict as --workers 1.
        cfgs_a = [cfg_a(it) for it in items]
        cfgs_b = [cfg_b(it) for it in items]
        multi = self.trials > 1 or any(self._task_trials.get(it.id, 1) > 1 for it in items)
        if not multi:
            slots = [rng.randrange(self.surface.draws) for _ in items]
            if self.workers > 1 and len(items) > 1:
                try:
                    with ThreadPoolExecutor(max_workers=min(self.workers, len(items))) as pool:
                        pairs = list(
                            pool.map(
                                lambda args: self.surface.pair_at(*args),
                                zip(items, cfgs_a, cfgs_b, slots, strict=True),
                            )
                        )
                except Exception:
                    # ThreadPoolExecutor.__exit__ already waited for in-flight peers
                    # to finish; flush now so every completed paid episode persists
                    self.surface.flush()
                    raise
                it_pairs = iter(pairs)
                res = eval_pair(items, lambda _it: next(it_pairs))
            else:
                it_args = iter(zip(cfgs_a, cfgs_b, slots, strict=True))
                res = eval_pair(
                    items,
                    lambda it: self.surface.pair_at(it, *next(it_args)),
                )
            meta_pairs = [
                (it.id, *self.surface.pair_meta_at(it, ca, cb, s))
                for it, ca, cb, s in zip(items, cfgs_a, cfgs_b, slots, strict=True)
            ]
            return res, meta_pairs

        # Multi-trial per case: sample k_it distinct draw slots per task, keeping
        # the task as the paired statistical unit (n == len(items), never trials).
        slot_lists: list[list[int]] = []
        for it in items:
            k_it = self._task_trials.get(it.id, self.trials)
            if self.surface.draws > k_it and not self._task_trials:
                slot_lists.append(sorted(rng.sample(range(self.surface.draws), k_it)))
            else:
                slot_lists.append(list(range(k_it)))
        flat_args: list[tuple[Task, dict, dict, int]] = [
            (it, ca, cb, s)
            for it, ca, cb, sl in zip(items, cfgs_a, cfgs_b, slot_lists, strict=True)
            for s in sl
        ]
        if self.workers > 1 and len(flat_args) > 1:
            try:
                with ThreadPoolExecutor(max_workers=min(self.workers, len(flat_args))) as pool:
                    flat_pairs = list(pool.map(lambda args: self.surface.pair_at(*args), flat_args))
            except Exception:
                self.surface.flush()
                raise
        else:
            flat_pairs = [self.surface.pair_at(*args) for args in flat_args]

        grouped: list[tuple[list[float], list[float]]] = []
        meta_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        pos = 0
        for it, ca, cb, sl in zip(items, cfgs_a, cfgs_b, slot_lists, strict=True):
            b_scores: list[float] = []
            m_scores: list[float] = []
            for j, s in enumerate(sl):
                b_sc, m_sc = flat_pairs[pos]
                pos += 1
                b_scores.append(b_sc)
                m_scores.append(m_sc)
                bm, mm = self.surface.pair_meta_at(it, ca, cb, s)
                meta_pairs.append((f"{it.id}#t{j + 1}", bm, mm))
            grouped.append((b_scores, m_scores))
        it_grouped = iter(grouped)
        k_report = (
            self.pass_k
            if self.pass_k is not None
            else (self.trials if self.trials > 1 else None)
        )
        res = eval_pair_trials(items, lambda _it: next(it_grouped), k=k_report)
        return res, meta_pairs

    def _measure(
        self,
        items: list[Task],
        cfg_a: Callable[[Task], dict],
        cfg_b: Callable[[Task], dict],
        rng: random.Random,
    ) -> PairedResult:
        res, _ = self._measure_with_meta(items, cfg_a, cfg_b, rng)
        return res

    def _region_measure_with_meta(
        self,
        items: list[Task],
        base_config: dict,
        committed: list[Mutation],
        candidate: Mutation | None,
        scope_fn: Callable[[Task], bool],
        rng: random.Random,
    ) -> tuple[PairedResult, list[tuple[str, dict[str, Any], dict[str, Any]]]]:
        region = [t for t in items if scope_fn(t)]

        def cfg_base(t: Task) -> dict:
            return effective_config(base_config, committed, t)

        def cfg_mut(t: Task) -> dict:
            c = effective_config(base_config, committed, t)
            if candidate is not None:
                c = apply_mutation(c, candidate, t)
            return c

        return self._measure_with_meta(region, cfg_base, cfg_mut, rng)

    def _region_measure(
        self,
        items: list[Task],
        base_config: dict,
        committed: list[Mutation],
        candidate: Mutation | None,
        scope_fn: Callable[[Task], bool],
        rng: random.Random,
    ) -> PairedResult:
        res, _ = self._region_measure_with_meta(
            items, base_config, committed, candidate, scope_fn, rng
        )
        return res

    def _decide_measure(
        self, m: PairedResult, alpha_look: float
    ) -> tuple[Verdict | None, float, tuple[float, float]]:
        """Decide a measured panel under the gate's active mode.

        Returns ``(verdict_or_none, deciding_p, ci_at_1_minus_alpha)``.
        In both modes the interval is the exact inversion of the deciding test.
        Under ``multiplicity='e_lond'``, commits use true finite-sample betting
        e-values (``E_t >= 1 / alpha_look``) rather than p-values.
        """
        level = 1 - alpha_look
        if self.multiplicity == "e_lond":
            if self.mode == "non_inferior":
                ci = m.non_inferiority_ci(level=level)
                e_ni = betting_ni_e(m, self.margin)
                e_inf = betting_inferiority_e(m, self.margin)
                p_ni = min(1.0, 1.0 / e_ni) if e_ni > 0.0 else 1.0
                if m.n >= self.min_n:
                    if (math.isinf(e_ni) and alpha_look > 0.0) or (
                        e_ni * alpha_look >= 1.0 - 1e-12
                    ):
                        return Verdict.COMMIT, p_ni, ci
                    if (math.isinf(e_inf) and alpha_look > 0.0) or (
                        e_inf * alpha_look >= 1.0 - 1e-12
                    ):
                        p_inf = min(1.0, 1.0 / e_inf) if e_inf > 0.0 else 1.0
                        return Verdict.REJECT, p_inf, ci
                return None, p_ni, ci
            ci = m.ci(level=level)
            e_sup = betting_superiority_e(m)
            e_harm = betting_inferiority_e(m, margin=0.0)
            p_markov = min(1.0, 1.0 / e_sup) if e_sup > 0.0 else 1.0
            if m.n >= self.min_n:
                if m.diff > 0.0 and (
                    (math.isinf(e_sup) and alpha_look > 0.0)
                    or (e_sup * alpha_look >= 1.0 - 1e-12)
                ):
                    return Verdict.COMMIT, p_markov, ci
                if m.diff < 0.0 and (
                    (math.isinf(e_harm) and alpha_look > 0.0)
                    or (e_harm * alpha_look >= 1.0 - 1e-12)
                ):
                    p_harm = min(1.0, 1.0 / e_harm) if e_harm > 0.0 else 1.0
                    return Verdict.REJECT, p_harm, ci
            return None, p_markov, ci

        if self.mode == "non_inferior":
            ci = m.non_inferiority_ci(level=level)
            p_ni = non_inferiority_p(m, self.margin)
            if m.n >= self.min_n:
                if ci[0] > -self.margin:
                    return Verdict.COMMIT, p_ni, ci
                if ci[1] < -self.margin:
                    return Verdict.REJECT, inferiority_p(m, self.margin), ci
            return None, p_ni, ci

        ci = m.ci(level=level)
        if m.n >= self.min_n and m.p < alpha_look:
            if m.diff > 0:
                return Verdict.COMMIT, m.p, ci
            if m.diff < 0:
                return Verdict.REJECT, m.p, ci
        return None, m.p, ci

    def _transfer_probe(
        self,
        base_config: dict,
        committed: list[Mutation],
        candidate: Mutation,
        scope_fn: Callable[[Task], bool],
        rng: random.Random,
        dev_diff: float,
    ) -> tuple[bool, PairedResult | None, str | None, dict[str, Any] | None]:
        """Pre-COMMIT check on fresh probe items. Pass when there is no probe
        deck or nothing to measure. Enforces all active guardrails (cost,
        latency, zero-tolerance safety), and fails on significant harm or (in
        superiority mode) when the probe sits significantly below
        _TRANSFER_RETENTION of the dev gain."""
        if self.probe is None:
            return True, None, None, None
        m, probe_meta = self._region_measure_with_meta(
            self.probe.items, base_config, committed, candidate, scope_fn, rng
        )
        gr_probe: dict[str, Any] | None = None
        if self.guardrails is not None and self.guardrails.active and probe_meta:
            gr_probe = evaluate_guardrails(self.guardrails, probe_meta, stage="probe")
            if gr_probe is not None and not gr_probe["passed"]:
                return False, m, "guardrail_violation", gr_probe
        if m.n < 4:
            return True, m, None, gr_probe
        if self.mode == "non_inferior":
            if m.non_inferiority_ci(level=1 - self.alpha)[1] < -self.margin:
                return False, m, "harm", gr_probe
            return True, m, None, gr_probe
        if _harm(m, self.alpha):
            return False, m, "harm", gr_probe
        if dev_diff > 0 and below_target_p(m, _TRANSFER_RETENTION * dev_diff) < self.alpha:
            return False, m, "no_transfer", gr_probe
        return True, m, None, gr_probe

    # ---- scope correction ----------------------------------------------------

    def _scope_candidates(self, region: list[Task], scope_ast: Any) -> list[Any]:
        """Single-feature refinements of the declared scope, built from the
        declared tag vocabulary (tags.* only, data fields are payload, not a
        scoping contract) at values actually observed in-region: eq for
        str/bool fields, ge/le for numerics."""
        from .scope import _get

        conds: list[Any] = []
        seen: set[str] = set()
        for field, ftype in self.spec.fields.items():
            if not field.startswith("tags."):
                continue
            values = {
                _get(t.features, field)
                for t in region
                if _get(t.features, field) is not None
            }
            # sorted for a deterministic candidate order across processes,
            # set iteration order shifts the rng stream otherwise
            for v in sorted(values, key=repr):
                if ftype in (int, float):
                    for op in ("ge", "le"):
                        key = f"{op}:{field}:{v}"
                        if key not in seen:
                            seen.add(key)
                            conds.append(("and", scope_ast, (op, field, v)))
                elif isinstance(v, str | bool):
                    key = f"eq:{field}:{v}"
                    if key not in seen:
                        seen.add(key)
                        conds.append(("and", scope_ast, ("eq", field, v)))
        return conds

    def _scope_scan(
        self,
        items: list[Task],
        base_config: dict,
        committed: list[Mutation],
        candidate: Mutation,
        rng: random.Random,
        alpha: float,
    ) -> dict[str, Any]:
        """Measure effect inside vs outside each refinement; keep refinements
        that concentrate the effect: inside positive, outside ~flat, and
        inside significantly above outside at `alpha`. Without that last
        test a uniform gain narrows whenever noise dips one side."""
        region = [t for t in items if candidate.fires(t)]
        # a callable scope has no AST to refine, and a tag-refined "inside"
        # arm would measure tasks the callable never fires on
        if len(region) < 4 or candidate.scope_fn is not None:
            return {"cands": [], "n_tested": 0}
        base_ast = candidate.scope_ast if candidate.scope_ast is not None else ("all",)
        out = []
        n_tested = 0
        for cond in self._scope_candidates(region, base_ast):
            inside = [t for t in region if evaluate(cond, t.features)]
            outside = [t for t in region if not evaluate(cond, t.features)]
            if len(inside) < 4 or len(outside) < 4:
                continue  # a split needs evidence on both sides
            n_tested += 1
            m_in, in_meta = self._region_measure_with_meta(
                items, base_config, committed, candidate,
                lambda t, c=cond: evaluate(c, t.features), rng,
            )
            m_out = self._region_measure(
                items, base_config, committed, candidate,
                lambda t, c=cond: candidate.fires(t) and not evaluate(c, t.features), rng,
            )
            # concentrated = inside positive AND outside gain is immaterial
            # (< CONCENTRATION_FLOOR). A sub-floor outside benefit doesn't
            # justify forfeiting the declared scope's claim; significance
            # of the inside effect is still enforced by Bonferroni below.
            concentrated = (
                m_in.diff > _EPS
                and m_out.diff <= _CONCENTRATION_FLOOR
                and gap_p(m_in, m_out) < alpha
            )
            if concentrated:
                out.append({"cond": cond, "in": m_in, "out": m_out, "in_meta": in_meta})
        out.sort(key=lambda c: c["in"].p)
        return {"cands": out, "n_tested": n_tested}

    def _accept_correction(
        self,
        scan: dict[str, Any],
        base_config: dict,
        committed: list[Mutation],
        candidate: Mutation,
        alpha: float,
        rng: random.Random,
    ) -> dict[str, Any] | None:
        """Accept the best scan candidate that survives Bonferroni on dev
        plus a probe-side confirm (Fisher combine + no measured harm)."""
        cands = scan["cands"]
        n_tested = max(scan["n_tested"], 1)
        for cand in cands[:3]:
            m_in = cand["in"]
            if m_in.p >= alpha / n_tested:
                continue
            # narrowing claims the effect lives inside and not outside, so
            # the inside-vs-outside difference carries the same correction
            if gap_p(m_in, cand["out"]) >= alpha / n_tested:
                continue
            gr_in = evaluate_guardrails(
                self.guardrails, cand.get("in_meta") or [], stage="scope_correct"
            )
            if gr_in is not None and not gr_in["passed"]:
                continue
            narrowed = Mutation(
                id=candidate.id,
                kind=candidate.kind,
                patch=candidate.patch,
                scope=cand["cond"],
                family=candidate.family,
                payload=candidate.payload,
                apply=candidate.apply,
                partner=candidate.partner,
            )
            probe_ok = True
            probe_p = None
            if self.probe is not None:
                pm = self._region_measure(
                    self.probe.items, base_config, committed, narrowed, narrowed.fires, rng
                )
                probe_p = pm.p
                ok, _, _, _ = self._transfer_probe(
                    base_config, committed, narrowed, narrowed.fires, rng, m_in.diff
                )
                probe_ok = ok and (pm.n < 4 or fisher_p(m_in.p, pm.p) < alpha / n_tested)
            if probe_ok:
                return {
                    "narrowed": narrowed,
                    "m_in": m_in,
                    "m_out": cand["out"],
                    "probe_p": probe_p,
                    "n_tested": n_tested,
                    "guardrails": gr_in,
                }
        return None

    def _scope_correct(
        self,
        base_config: dict,
        committed: list[Mutation],
        candidate: Mutation,
        alpha: float,
        rng: random.Random,
    ) -> dict[str, Any] | None:
        """Scan refinements on dev; accept the best that survives Bonferroni.
        Callable scopes can't be refined (nothing to introspect)."""
        if candidate.scope_fn is not None:
            return None
        scan = self._scope_scan(self.dev.items, base_config, committed, candidate, rng, alpha)
        return self._accept_correction(scan, base_config, committed, candidate, alpha, rng)

    # ---- G2: direction-blind synthesis ----------------------------------------

    def _draw_fresh(
        self,
        region_fn: Callable[[Task], bool],
        n: int,
        rng: random.Random,
        batch_key: str | None = None,
    ) -> list[Task]:
        """Fresh in-region items for a synthesis round: from the user's
        generator callable, or the consumable reserve deck (drawn without
        replacement). Generated batches are cached under `batch_key`, which
        names the region and the round, never the mutation's payload."""
        if self._generate is not None:
            # re-filter through the region predicate, since the generator sees the
            # discordant region, but only in-region items may join the pool.
            # A minted id that repeats a known item (or itself) is dropped, it
            # would be the same item measured twice
            known = self._known_ids()
            fresh: list[Task] = []
            store = self.surface.cache.generated
            key = None
            if batch_key is not None:
                gen_name = default_run_name(self._generate)
                key = f"{gen_name}|{self.surface.name}|{batch_key}|n={n}"
            if key is not None and key in store:
                minted = [Task(id=d["id"], tags=d["tags"], data=d["data"]) for d in store[key]]
            else:
                gen_provider_budgeted = bool(
                    getattr(self._generate, "_gateadapt_provider_budgeted", False)
                )
                gen_reserved = 0.0
                if self.surface.budget is not None and not gen_provider_budgeted:
                    try:
                        gen_reserved = self.surface.budget.reserve(
                            "generate()",
                            estimated_cost=self.max_generate_cost_usd,
                            is_request=True,
                        )
                    except AgentError:
                        self.surface.flush()
                        raise
                try:
                    if self.surface.budget is not None:
                        with self.surface.budget.activate():
                            raw = list(self._generate(region_fn, n, rng))
                    else:
                        raw = list(self._generate(region_fn, n, rng))
                except AgentError:
                    if self.surface.budget is not None and not gen_provider_budgeted:
                        try:
                            self.surface.budget.commit(
                                gen_reserved, gen_reserved, "generate() failed attempt", is_request=True
                            )
                        except AgentError:
                            pass
                    self.surface.flush()
                    raise
                except Exception as e:  # noqa: BLE001, the user's generator failed
                    if self.surface.budget is not None and not gen_provider_budgeted:
                        try:
                            self.surface.budget.commit(
                                gen_reserved, gen_reserved, "generate() failed attempt", is_request=True
                            )
                        except AgentError:
                            pass
                    # what was measured so far is real work, keep it
                    self.surface.flush()
                    raise AgentError(
                        f"generate() raised {type(e).__name__}: {e}"
                    ) from e
                else:
                    if self.surface.budget is not None and not gen_provider_budgeted:
                        self.surface.budget.commit(
                            gen_reserved, gen_reserved, "generate()", is_request=True
                        )
                minted = []
                for item in raw:
                    if isinstance(item, Task):
                        minted.append(item)
                        continue
                    if not isinstance(item, Mapping) or not item.get("id"):
                        self.surface.flush()
                        raise AgentError(
                            f"generate() returned a {type(item).__name__}; it must "
                            "return Task objects or mappings with an 'id' key"
                        )
                    # same shape the batch cache rehydrates; JSON-minded
                    # generators are natural enough to accept, but tags and
                    # data must really be mappings or downstream scope
                    # evaluation crashes outside any guard
                    bad = next(
                        (k for k in ("tags", "data") if item.get(k) is not None and not isinstance(item.get(k), Mapping)),
                        None,
                    )
                    if bad is not None:
                        self.surface.flush()
                        raise AgentError(
                            f"generate() returned task {item['id']!r} with {bad!r} "
                            f"of type {type(item[bad]).__name__}; it must be a mapping"
                        )
                    minted.append(
                        Task(
                            id=str(item["id"]),
                            tags=dict(item.get("tags") or {}),
                            data=dict(item.get("data") or {}),
                        )
                    )
                if key is not None:
                    store[key] = [{"id": t.id, "tags": t.tags, "data": t.data} for t in minted]
                    self.surface.flush()
            for t in minted:
                if region_fn(t) and t.id not in known:
                    known.add(t.id)
                    fresh.append(t)
            return fresh
        if self._reserve is None:
            return []
        rng.shuffle(self._reserve)
        taken = [t for t in self._reserve if region_fn(t)][:n]
        taken_ids = {t.id for t in taken}
        self._reserve = [t for t in self._reserve if t.id not in taken_ids]
        return taken

    def _synthesize(
        self,
        base_config: dict,
        committed: list[Mutation],
        resolved: Mutation,
        pool: AlphaPool,
        rng: random.Random,
    ) -> tuple[Verdict, list[dict[str, Any]]]:
        """Direction-blind synthesis. Only the discordant region is described,
        never the mutation's payload or sign. Fresh items join the dev deck
        (the only deck that may grow); each round's second half joins a
        cumulative test pool measured at the look's own alpha. A decided look
        refunds its quarter; an unresolved look forfeits it."""
        rounds: list[dict[str, Any]] = []
        test_pool: list[Task] = []
        for k in range(1, self.looks):  # look 1 was the dev measurement
            alpha_k = self._reserve_look(pool, resolved.family_name)
            if alpha_k <= 0:
                rounds.append({"k": k, "reason": "looks_exhausted"})
                break
            fresh = self._draw_fresh(
                resolved.fires,
                self.items_per_round,
                rng,
                batch_key=(
                    f"{resolved.id}|{json.dumps(to_jsonable(resolved.scope_ast))}|round={k}"
                    if resolved.scope_fn is None
                    else None  # a callable region has no stable identity to key on
                ),
            )
            if not fresh:
                # nothing new to measure: re-testing the same pool at a fresh
                # alpha would only be another look at old data. Give the
                # look back and stop
                self._refund(pool, resolved.family_name, alpha_k)
                rounds.append({"k": k, "reason": "no_fresh_items"})
                break
            self.dev.add(fresh)
            test_pool.extend(fresh[len(fresh) // 2 :])
            m, meta_pairs = self._region_measure_with_meta(
                test_pool, base_config, committed, resolved, resolved.fires, rng
            )
            gr = evaluate_guardrails(self.guardrails, meta_pairs, stage="synthesis")
            v, p_val, _ci = self._decide_measure(m, alpha_k)
            if gr is not None and not gr["passed"]:
                v = Verdict.REJECT
            rounds.append(
                {
                    "k": k,
                    "items_drawn": len(fresh),
                    "test_n": m.n,
                    "diff": m.diff,
                    "p": p_val,
                    "alpha": alpha_k,
                    "verdict": v.value if v else "inconclusive",
                }
            )
            if v is not None:
                self._refund(pool, resolved.family_name, alpha_k)
                if v == Verdict.REJECT:
                    p_fdr_k = 1.0 if (gr is not None and not gr["passed"]) else self._fdr_commit_p(m, p_val)
                    self._observe_fdr(pool, resolved.family_name, p_fdr_k, discovered=False)
                return v, rounds, m, gr
            self._observe_fdr(
                pool, resolved.family_name, self._fdr_commit_p(m, p_val), discovered=False
            )
        return Verdict.ABSTAIN_WITH_RECORD, rounds, None, None

    # ---- G3: lifecycle probe, conditional promotion, drift --------------------

    def _conditional_with_meta(
        self,
        items: list[Task],
        base_config: dict,
        x: Mutation,
        y: Mutation,
        rng: random.Random,
    ) -> tuple[ConditionalResult, list[tuple[str, dict[str, Any], dict[str, Any]]]]:
        """4-arm paired interaction estimate plus partner-vs-joint telemetry
        pairs `(task_id, partner_meta, joint_meta)` at the shared draw slot(s).
        Honors `trials` / `task_trials` by averaging k draws per task so the
        task remains the paired unit."""
        others = [c for c in self.committed if c is not x and c.id != y.id]
        slot_lists = [self._slots_for_task(t, rng) for t in items]
        cfgs_y = [effective_config(base_config, others + [y], t) for t in items]
        cfgs_xy = [apply_mutation(cy, x, t) for t, cy in zip(items, cfgs_y, strict=True)]

        def quad_for(
            t: Task, idxs: list[int], cy: dict, cxy: dict
        ) -> tuple[float, float, float, float]:
            cfg_base = effective_config(base_config, others, t)
            cfg_x = apply_mutation(cfg_base, x, t)
            s00 = s01 = s10 = s11 = 0.0
            for idx in idxs:
                s00 += self.surface.draw(t, cfg_base, idx)
                s01 += self.surface.draw(t, cy, idx)
                s10 += self.surface.draw(t, cfg_x, idx)
                s11 += self.surface.draw(t, cxy, idx)
            k = len(idxs)
            return (s00 / k, s01 / k, s10 / k, s11 / k)

        if self.workers > 1 and len(items) > 1:
            try:
                with ThreadPoolExecutor(max_workers=min(self.workers, len(items))) as pool:
                    quads = list(
                        pool.map(
                            lambda args: quad_for(*args),
                            zip(items, slot_lists, cfgs_y, cfgs_xy, strict=True),
                        )
                    )
            except Exception:
                self.surface.flush()
                raise
            it_quads = iter(quads)
            res = eval_conditional(items, lambda _it: next(it_quads))
        else:
            it_args = iter(zip(slot_lists, cfgs_y, cfgs_xy, strict=True))
            res = eval_conditional(items, lambda it: quad_for(it, *next(it_args)))
        meta_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for it, cy, cxy, idxs in zip(items, cfgs_y, cfgs_xy, slot_lists, strict=True):
            for s in idxs:
                meta_pairs.append((it.id, *self.surface.pair_meta_at(it, cy, cxy, s)))
        return res, meta_pairs

    def _conditional(
        self,
        items: list[Task],
        base_config: dict,
        x: Mutation,
        y: Mutation,
        rng: random.Random,
    ) -> ConditionalResult:
        """4-arm paired interaction estimate: x's marginal with partner y vs
        without, minus y's own marginal. One slot drives all four configs,
        base (committed minus the pair), y alone, x alone, joint."""
        res, _ = self._conditional_with_meta(items, base_config, x, y, rng)
        return res

    def _revoke(
        self, mutation: Mutation, reason: str, detail: dict | None = None
    ) -> dict[str, Any]:
        """Remove a committed artifact: bookkeeping + ledger event. Revocation
        is an event, not a deletion, the artifact stays on the record."""
        self.committed = [c for c in self.committed if c is not mutation]
        self.promoted_via.pop(mutation.id, None)
        self._artifact_policies.pop(mutation.id, None)
        if mutation.id not in self.revoked:
            self.revoked.append(mutation.id)
        ev = {"event": "revoke", "artifact_id": mutation.id, "reason": reason}
        if detail:
            ev["detail"] = detail
        self._emit_ledger({**ev})
        return ev

    def _overlap(self, x: Mutation, y: Mutation) -> list[Task]:
        """Probe items where both scopes fire, the interaction region."""
        if self.probe is None:
            return []
        return [t for t in self.probe.items if x.fires(t) and y.fires(t)]

    def _revoke_orphans(self) -> list[dict[str, Any]]:
        """Revoke any committed artifact whose declared or promoted partner is
        no longer committed (repeating until fixed point for chains)."""
        events: list[dict[str, Any]] = []
        while True:
            committed_ids = {m.id for m in self.committed}
            found = False
            for m in list(self.committed):
                dep = m.partner or self.promoted_via.get(m.id)
                if dep and dep not in committed_ids:
                    events.append(
                        self._revoke(m, "partner_absent", {"partner": dep})
                    )
                    found = True
            if not found:
                break
        return events

    def _lifecycle_probe(
        self,
        base_config: dict,
        rng: random.Random,
        *,
        selected_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """After every commit: orphan check (a conditional artifact whose
        partner left the set is revoked), then the pairwise interaction probe
       , joint gains become interaction detections, joint harms revoke the
        artifact whose effect inverted. Runs on the fresh probe deck.

        When `selected_ids` is provided (filtered audit), pairwise probing is
        restricted to pairs whose members are both in `selected_ids`, while
        orphan cleanup still covers the full committed set."""
        events: list[dict[str, Any]] = self._revoke_orphans()
        live = [
            m for m in self.committed if selected_ids is None or m.id in selected_ids
        ]
        for i, x in enumerate(live):
            for y in live[i + 1 :]:
                live_ids = {m.id for m in self.committed}
                if x.id not in live_ids or y.id not in live_ids:
                    continue
                region = self._overlap(x, y)
                if len(region) < self.min_n:
                    continue
                for a, b in ((x, y), (y, x)):
                    if a.id not in {m.id for m in self.committed}:
                        continue  # already revoked by the other direction
                    res = self._conditional(region, base_config, a, b, rng)
                    # generic evaluators return noisy zero for a non-
                    # interaction, require a discordant-gain skew so noise
                    # alone can't fabricate a detection or a conflict
                    decisive = sign_test_p(res.pos, res.neg) < _SIGN_TAIL
                    if not decisive:
                        continue  # try the other direction, joint configs can differ
                    if res.gain >= self.pairwise_min_gain:
                        # canonical pair key, one interaction per pair, not
                        # one per direction
                        pair = "+".join(sorted((a.id, b.id)))
                        if pair not in self.interactions:
                            self.interactions.append(pair)
                            ev = {"event": "interaction", "pair": pair, "gain": res.gain}
                            events.append(ev)
                            self._emit_ledger({**ev})
                        break  # a decisive direction settles the pair
                    # a conflict means the joint scores below what the
                    # score ceiling lets the additive pair reach: real
                    # cancellation. A saturated pair lands on the cap
                    # and must not convict, every bounded score reads
                    # subadditive there
                    if res.shortfall >= self.conflict_min:
                        for m, other in ((a, b), (b, a)):
                            if m.id in {mm.id for mm in self.committed}:
                                events.append(
                                    self._revoke(
                                        m,
                                        "interaction_conflict",
                                        {
                                            "partner": other.id,
                                            "gain": res.gain,
                                            "shortfall": res.shortfall,
                                        },
                                    )
                                )
                        events.extend(self._revoke_orphans())
                        break
        return events

    def _retry_deferred(
        self, base_config: dict, rng: random.Random
    ) -> list[dict[str, Any]]:
        """Each new commit re-opens the deferred queue: an artifact that
        abstained inert now gets measured *conditional on* each committed
        partner whose region overlaps. A conditional gain promotes it, the
        lifecycle instrument, costing no pool look. Retries only count
        when an overlap region was actually probed."""
        events: list[dict[str, Any]] = []
        still: list[list] = []
        for m, retries in self.deferred:
            if retries >= _MAX_DEFERRED_RETRIES:
                still.append([m, retries])
                continue
            promoted = probed = False
            for b in list(self.committed):
                region = self._overlap(m, b)
                if len(region) < self.min_n:
                    continue
                probed = True
                res, meta_pairs = self._conditional_with_meta(region, base_config, m, b, rng)
                if (
                    res.gain >= self.pairwise_min_gain
                    and res.joint_diff > 0
                    and sign_test_p(res.pos, res.neg) < _SIGN_TAIL
                ):
                    stored_pol = self._deferred_policies.get(m.id)
                    stored_gr = (
                        Guardrails.from_dict(stored_pol.get("guardrails"))
                        if stored_pol and isinstance(stored_pol.get("guardrails"), dict)
                        else None
                    )
                    gr_checks: list[dict[str, Any]] = []
                    for g_policy in (stored_gr, self.guardrails):
                        if g_policy is not None and g_policy.active:
                            res_g = evaluate_guardrails(g_policy, meta_pairs, stage="promotion")
                            if res_g is not None:
                                gr_checks.append(res_g)
                    failed_gr = [g for g in gr_checks if not g["passed"]]
                    if failed_gr:
                        if len(failed_gr) == 1:
                            gr_out = failed_gr[0]
                        else:
                            breaches: list[dict[str, Any]] = []
                            seen_b: set[tuple[str, str]] = set()
                            for g in failed_gr:
                                for br in g.get("breaches", []):
                                    k = (str(br.get("rule")), str(br.get("message")))
                                    if k not in seen_b:
                                        seen_b.add(k)
                                        breaches.append(br)
                            gr_out = {**failed_gr[0], "passed": False, "breaches": breaches}
                        events.append(
                            {
                                "event": "promotion_blocked",
                                "artifact_id": m.id,
                                "partner": b.id,
                                "reason": "guardrail_violation",
                                "guardrails": gr_out,
                            }
                        )
                        continue
                    gr = gr_checks[0] if gr_checks else None
                    # promotion is conditional on b. The artifact's commit is
                    # valid only while b stays committed. Copy m instead of
                    # mutating in place so a budget/error rollback never leaves
                    # a stale partner on the still-deferred Mutation object.
                    promoted_m = replace(m, partner=m.partner or b.id)
                    self.promoted_via[promoted_m.id] = b.id
                    self._admit_committed(promoted_m)
                    eff_policy = dict(stored_pol) if stored_pol is not None else self._current_policy()
                    combined_gr = Guardrails.combine(stored_gr, self.guardrails)
                    eff_policy["guardrails"] = (
                        combined_gr.to_dict() if combined_gr is not None else None
                    )
                    self._artifact_policies[promoted_m.id] = eff_policy
                    self._deferred_policies.pop(promoted_m.id, None)
                    pair = "+".join(sorted((promoted_m.id, b.id)))
                    if pair not in self.interactions:
                        self.interactions.append(pair)
                    ev = {
                        "event": "promote",
                        "artifact_id": promoted_m.id,
                        "partner": b.id,
                        "gain": res.gain,
                    }
                    events.append(ev)
                    detail: dict[str, Any] = {
                        "via_deferred": True,
                        "partner": b.id,
                        "gain": res.gain,
                        "joint_diff": res.joint_diff,
                        "region_n": res.n,
                        "state_after": LifecycleState.CONDITIONAL.value,
                    }
                    if gr is not None:
                        detail["guardrails"] = gr
                    self._emit_ledger(
                        {
                            "event": "verdict",
                            "artifact": promoted_m.to_dict(),
                            "verdict": Verdict.COMMIT.value,
                            "detail": detail,
                            "declared_scope": promoted_m.scope_text,
                            "episodes": self.surface.episodes,
                            "policy": eff_policy,
                        }
                    )
                    events += self._lifecycle_probe(base_config, rng)
                    promoted = True
                    break
            if not promoted:
                if probed:
                    # the retry cap must hold across processes, or every CI
                    # run would hand a deferred artifact a fresh budget
                    self._emit_ledger({"event": "deferred_retry", "artifact_id": m.id})
                still.append([m, retries + (1 if probed else 0)])
        self.deferred = still
        return events

    def _after_commit(
        self, base_config: dict, rng: random.Random
    ) -> list[dict[str, Any]]:
        events = self._lifecycle_probe(base_config, rng)
        if self.multiplicity != "e_lond":
            events = events + self._retry_deferred(base_config, rng)
        return events

    def shift(self, dev: list[Task] | None = None, probe: list[Task] | None = None) -> None:
        """Epoch boundary: swap in today's decks. Drift is a swap, not growth,
        the probe reserve always models the population the gate now serves.
        The cache namespaces by epoch so stale episodes can't be re-served
        for same-id items under a shifted world."""
        self._epoch += 1
        self.surface.name = f"{self.surface.name}@{self._epoch}"
        if dev is not None:
            self.dev = Deck(DeckRole.DEV, list(dev))
        if probe is not None:
            self.probe = Deck(DeckRole.PROBE, list(probe))
        self._check_decks()

    def advance_epoch(
        self,
        base_config: dict,
        dev: list[Task] | None = None,
        probe: list[Task] | None = None,
    ) -> list[Decision]:
        """Drift epoch: shift the decks, then re-audit every committed
        mutation on the new probe reserve, measured harm revokes, a starved
        region keeps but records."""
        self.shift(dev=dev, probe=probe)
        tasks = self.probe.items if self.probe is not None else None
        return self.audit(base_config, tasks=tasks)

    # ---- the admission pipeline ----------------------------------------------

    def admit(self, base_config: dict, mutation: Mutation) -> Decision:
        rng = self._rng(mutation.id)
        self._n_decisions += 1
        pool = self._pool(mutation)
        dev_ids = {t.id for t in self.dev.items}

        violations = g0_check(mutation, self.spec, dev_ids)
        if violations:
            return self._record(mutation, Verdict.REJECT, {"g0_violations": violations}, rng)

        # look 1 is the dev measurement, at the look's own alpha (wealth/looks).
        # Sync from ledger before starting, then buffer alpha transactions so
        # any InputError / AgentError rolls back cleanly without spending alpha
        # or writing look_spend events.
        self._sync_pool_from_ledger(pool, mutation.family_name)
        if isinstance(pool, OnlineFDRPool | ELOND):
            saved_snap: dict[str, Any] | None = pool.snapshot()
            saved_spent, saved_looks = 0.0, 0
        else:
            saved_snap = None
            saved_spent, saved_looks = pool._spent, pool._look_index
        self._pending_alpha = []
        alpha1 = self._reserve_look(pool, mutation.family_name)
        if alpha1 <= 0:
            return self._record(
                mutation,
                Verdict.ABSTAIN_WITH_RECORD,
                {"reason": "family_budget_exhausted", "family": mutation.family_name},
                rng,
            )
        looks_trace: list[dict[str, Any]] = [{"look": 1, "alpha": alpha1, "where": "dev"}]

        try:
            return self._admit_body(base_config, mutation, pool, alpha1, looks_trace, rng)
        except BaseException:
            if isinstance(pool, OnlineFDRPool | ELOND) and saved_snap is not None:
                pool.restore(saved_snap)
            elif isinstance(pool, AlphaPool):
                pool._spent = saved_spent
                pool._look_index = saved_looks
            self._pending_alpha = []
            raise

    def _admit_body(
        self,
        base_config: dict,
        mutation: Mutation,
        pool: AlphaPool | OnlineFDRPool | ELOND,
        alpha1: float,
        looks_trace: list[dict[str, Any]],
        rng: random.Random,
    ) -> Decision:
        m, meta_pairs = self._region_measure_with_meta(
            self.dev.items, base_config, self.committed, mutation, mutation.fires, rng
        )
        panel_ids = [str(r["id"]) for r in m.per_item]
        panel_rec = panel_fingerprint(panel_ids) if panel_ids else None
        overlap_info: dict[str, Any] | None = None
        if self.multiplicity == "saffron" and panel_ids:
            prior_events: list[dict[str, Any]] = []
            if self.ledger_path:
                prior_events.extend(
                    self._ledger_fdr_snapshot
                    if self.ledger_read_only
                    else read_ledger(self.ledger_path)
                )
            prior_events.extend(self._in_memory_verdicts)
            overlap_info = check_panel_overlap(prior_events, mutation.family_name, panel_ids)
            if overlap_info is not None and self.strict_panel_disjoint:
                raise InputError(
                    f"panel overlap detected for family {mutation.family_name!r} under SAFFRON: "
                    f"{overlap_info['max_overlap_tasks']} shared tasks "
                    f"({overlap_info['max_overlap_ratio'] * 100:.1f}%) across "
                    f"{overlap_info['overlapping_entries']} prior entries "
                    f"({', '.join(overlap_info['overlapping_artifacts'][:5])}); "
                    "use disjoint panels per PR or switch to --multiplicity e-lond / alpha-pool"
                )

        v1, p1, ci1 = self._decide_measure(m, alpha1)
        ci_level1 = 1 - alpha1
        span = self._bounds_span
        lo_b = self.bounds[0] if self.bounds is not None else 0.0
        base_detail: dict[str, Any] = {
            "family": mutation.family_name,
            "region_n": m.n,
            "dev_n": len(self.dev.items),
            "diff": m.diff * span,
            "diff_se": m.diff_se * span,
            "p": p1,
            "ci": [ci1[0] * span, ci1[1] * span],
            "ci_level": ci_level1,
            "wins": m.wins,
            "losses": m.losses,
            "base_mean": lo_b + m.base_mean * span,
            "alpha": alpha1,
            "looks": looks_trace,
        }
        if self.bounds is not None:
            base_detail["bounds"] = [self.bounds[0], self.bounds[1]]
        if panel_rec is not None:
            base_detail["panel"] = panel_rec
        if overlap_info is not None:
            base_detail["panel_overlap"] = overlap_info
        if self.mode == "non_inferior":
            base_detail["mode"] = "non_inferior"
            base_detail["margin"] = self.margin * span
        if m.trials_info is not None:
            base_detail["trials"] = m.trials_info
        flipped = _flipped_summary(m)
        if flipped:
            base_detail["flipped"] = flipped
        # Deprecated alias kept ONLY when ci_level == 0.95 (scheduled for removal in v1.0.0);
        # omitted whenever ci_level != 0.95 so scripts never silently misread a non-95% interval.
        if abs(ci_level1 - 0.95) < 1e-6:
            base_detail["ci95"] = base_detail["ci"]

        gr = evaluate_guardrails(self.guardrails, meta_pairs, stage="dev")
        if gr is not None:
            base_detail["guardrails"] = gr
            if not gr["passed"]:
                self._refund(pool, mutation.family_name, alpha1)
                self._observe_fdr(
                    pool,
                    mutation.family_name,
                    1.0,
                    discovered=False,
                    detail=base_detail,
                    e_fdr=0.0,
                )
                base_detail["caught_by"] = "guardrails"
                return self._record(mutation, Verdict.REJECT, base_detail, rng)

        p1_fdr = self._fdr_commit_p(m, p1)
        e1_fdr = self._fdr_commit_e(m) if self.multiplicity == "e_lond" else None

        if v1 == Verdict.COMMIT:
            if self.mode == "superiority" and self.multiplicity != "e_lond":
                # heterogeneity guard. If the effect concentrates in a subregion,
                # the correct verdict is a commit on the narrowed scope.
                corrected = self._scope_correct(
                    base_config, self.committed, mutation, alpha1, rng
                )
                if corrected is not None:
                    self._refund(pool, mutation.family_name, alpha1)
                    self._observe_fdr(
                        pool,
                        mutation.family_name,
                        p1_fdr,
                        discovered=True,
                        scope_corrected=True,
                        detail=base_detail,
                        e_fdr=e1_fdr,
                    )
                    return self._scope_corrected(mutation, corrected, base_detail, rng, base_config)
            ok, probe_m, why, gr_probe = self._transfer_probe(
                base_config, self.committed, mutation, mutation.fires, rng, m.diff
            )
            if not ok:
                self._refund(pool, mutation.family_name, alpha1)
                self._observe_fdr(
                    pool,
                    mutation.family_name,
                    p1_fdr,
                    discovered=False,
                    detail=base_detail,
                    e_fdr=e1_fdr,
                )
                self._note_probe_failure(base_detail, probe_m, why, gr_probe)
                return self._record(mutation, Verdict.REJECT, base_detail, rng)
            self._refund(pool, mutation.family_name, alpha1)
            self._observe_fdr(
                pool,
                mutation.family_name,
                p1_fdr,
                discovered=True,
                detail=base_detail,
                e_fdr=e1_fdr,
            )
            base_detail["transfer_probe"] = (
                "skipped (no probe deck)" if probe_m is None else "pass"
            )
            return self._commit(mutation, base_detail, rng, base_config)

        if v1 == Verdict.REJECT:
            if self.mode == "superiority" and self.multiplicity != "e_lond":
                corrected = self._scope_correct(
                    base_config, self.committed, mutation, alpha1, rng
                )
                if corrected is not None:
                    self._refund(pool, mutation.family_name, alpha1)
                    m_in = corrected["m_in"]
                    self._observe_fdr(
                        pool,
                        mutation.family_name,
                        self._fdr_commit_p(m_in, m_in.p),
                        discovered=True,
                        scope_corrected=True,
                        detail=base_detail,
                    )
                    return self._scope_corrected(mutation, corrected, base_detail, rng, base_config)
            self._refund(pool, mutation.family_name, alpha1)
            self._observe_fdr(
                pool,
                mutation.family_name,
                p1_fdr,
                discovered=False,
                detail=base_detail,
                e_fdr=e1_fdr,
            )
            return self._record(mutation, Verdict.REJECT, base_detail, rng)

        # inconclusive: in superiority mode scan for a heterogeneous subregion first,
        # then direction-blind synthesis if an item source exists.
        scan: dict[str, Any] = {"cands": []}
        resolved = mutation
        best_cand: dict[str, Any] | None = None
        if self.mode == "superiority" and self.multiplicity != "e_lond":
            scan = self._scope_scan(
                self.dev.items, base_config, self.committed, mutation, rng, alpha1
            )
            corrected = self._accept_correction(
                scan, base_config, self.committed, mutation, alpha1, rng
            )
            if corrected is not None:
                self._refund(pool, mutation.family_name, alpha1)
                m_in = corrected["m_in"]
                self._observe_fdr(
                    pool,
                    mutation.family_name,
                    self._fdr_commit_p(m_in, m_in.p),
                    discovered=True,
                    scope_corrected=True,
                    detail=base_detail,
                )
                return self._scope_corrected(mutation, corrected, base_detail, rng, base_config)
            # Filter scope candidates by guardrails on their scoped dev rows
            # before steering synthesis into a narrowed scope.
            eligible_cands: list[dict[str, Any]] = []
            for cand in scan["cands"]:
                gr_in = evaluate_guardrails(
                    self.guardrails, cand.get("in_meta") or [], stage="scope_correct"
                )
                if gr_in is not None and not gr_in["passed"]:
                    continue
                eligible_cands.append({**cand, "guardrails": gr_in})
            if eligible_cands:
                # a heterogeneous subregion was seen even if it didn't clear the
                # scan, synthesis steers into it, direction-blind
                best_cand = eligible_cands[0]
                resolved = Mutation(
                    id=mutation.id,
                    kind=mutation.kind,
                    patch=mutation.patch,
                    scope=best_cand["cond"],
                    family=mutation.family,
                    payload=mutation.payload,
                    apply=mutation.apply,
                    partner=mutation.partner,
                )

        self._observe_fdr(
            pool,
            mutation.family_name,
            p1_fdr,
            discovered=False,
            detail=base_detail,
            e_fdr=e1_fdr,
        )

        if self._generate is not None or self._reserve is not None:
            v2, rounds, m2, gr2 = self._synthesize(
                base_config, self.committed, resolved, pool, rng
            )
            base_detail["synthesis_rounds"] = rounds
            if m2 is not None:
                alpha_syn = float(rounds[-1]["alpha"]) if rounds and "alpha" in rounds[-1] else alpha1
                # the verdict rests on the cumulative test pool, so the
                # top-level stats must be that measurement, not the
                # inconclusive dev scan that triggered synthesis
                _v2, p2, ci2 = self._decide_measure(m2, alpha_syn)
                ci_level2 = 1 - alpha_syn
                base_detail.update(
                    {
                        "region_n": m2.n,
                        "diff": m2.diff * span,
                        "diff_se": m2.diff_se * span,
                        "p": p2,
                        "ci": [ci2[0] * span, ci2[1] * span],
                        "ci_level": ci_level2,
                        "wins": m2.wins,
                        "losses": m2.losses,
                        "base_mean": lo_b + m2.base_mean * span,
                        "decided_by": "synthesis_pool",
                    }
                )
                flipped2 = _flipped_summary(m2)
                if flipped2:
                    base_detail["flipped"] = flipped2
                else:
                    base_detail.pop("flipped", None)
                if abs(ci_level2 - 0.95) < 1e-6:
                    base_detail["ci95"] = base_detail["ci"]
                else:
                    base_detail.pop("ci95", None)
                if m2.trials_info is not None:
                    base_detail["trials"] = m2.trials_info
                if gr2 is not None:
                    base_detail["guardrails"] = gr2
                    if not gr2["passed"]:
                        base_detail["caught_by"] = "guardrails"
            if v2 == Verdict.COMMIT:
                ok, probe_m, why, gr_probe = self._transfer_probe(
                    base_config, self.committed, resolved, resolved.fires, rng, m2.diff
                )
                p2_fdr = self._fdr_commit_p(m2, p2) if m2 is not None else 1.0
                self._observe_fdr(
                    pool, mutation.family_name, p2_fdr, discovered=ok, detail=base_detail
                )
                if ok:
                    if resolved is not mutation and best_cand is not None:
                        return self._scope_corrected(
                            mutation,
                            {
                                "narrowed": resolved,
                                "m_in": best_cand["in"],
                                "m_out": best_cand["out"],
                                "guardrails": gr2 if gr2 is not None else best_cand.get("guardrails"),
                            },
                            base_detail,
                            rng,
                            base_config,
                        )
                    return self._commit(mutation, base_detail, rng, base_config)
                self._note_probe_failure(base_detail, probe_m, why, gr_probe)
                return self._record(mutation, Verdict.REJECT, base_detail, rng)
            if v2 == Verdict.REJECT:
                if isinstance(pool, OnlineFDRPool | ELOND):
                    base_detail["multiplicity"] = self.multiplicity
                    base_detail["fdr_hat"] = round(pool.fdp_hat, 6)
                return self._record(mutation, Verdict.REJECT, base_detail, rng)

        if self.mode == "non_inferior":
            need = non_inferiority_needed(m, self.margin, alpha=alpha1)
            unit = "items"
            at_effect = self.margin
            base_detail["ni_feasibility"] = non_inferiority_feasibility(
                m.n, self.margin, binary=m.binary, alpha=alpha1
            )
        elif m.decides_by_sign_test:
            # the deciding statistic here is the exact sign test, so the
            # honest hint is extra decisive pairs at the look's alpha, not
            # a normal-approximation task count. It is a best case: every
            # new discordant pair must land on the majority side
            need = sign_needed(m.wins, m.losses, alpha=alpha1)
            unit = "decisive_pairs"
            at_effect = max(abs(m.diff), 0.05)
        else:
            need = tasks_needed(
                effect=max(abs(m.diff), 0.05),
                base=max(m.base_mean, 0.02),
                alpha=self.alpha,
            ) - m.n
            unit = "items"
            at_effect = max(abs(m.diff), 0.05)
        base_detail["needed"] = {
            "have": m.n,
            "need": max(need, 0),
            "unit": unit,
            "at_effect": at_effect * span,
        }
        if m.n < self.min_n:
            # below min_n nothing can decide, whatever the statistic says
            base_detail["needed"]["min_items"] = self.min_n - m.n
        base_detail["reason"] = (
            "inconclusive" if m.n >= self.min_n else "region_too_small"
        )
        return self._record(mutation, Verdict.ABSTAIN_WITH_RECORD, base_detail, rng)

    # ---- verdict writers ------------------------------------------------------

    def _note_probe_failure(
        self,
        detail: dict,
        probe_m: PairedResult,
        why: str | None,
        gr_probe: dict[str, Any] | None = None,
    ) -> None:
        detail["caught_by"] = "transfer_probe"
        probe_p = (
            inferiority_p(probe_m, self.margin)
            if self.mode == "non_inferior" and why == "harm"
            else probe_m.p
        )
        probe_info: dict[str, Any] = {
            "n": probe_m.n,
            "diff": probe_m.diff,
            "wins": probe_m.wins,
            "losses": probe_m.losses,
            "p": probe_p,
            "reason": why,
        }
        if gr_probe is not None:
            probe_info["guardrails"] = gr_probe
            if gr_probe.get("breaches"):
                probe_info["breaches"] = gr_probe["breaches"]
        detail["probe"] = probe_info

    def _snapshot_lifecycle(self) -> dict[str, Any]:
        return {
            "committed": list(self.committed),
            "deferred": [[m, r] for m, r in self.deferred],
            "deferred_policies": dict(self._deferred_policies),
            "promoted_via": dict(self.promoted_via),
            "interactions": list(self.interactions),
            "revoked": list(self.revoked),
            "artifact_policies": dict(self._artifact_policies),
        }

    def _restore_lifecycle(self, snap: dict[str, Any]) -> None:
        self.committed = snap["committed"]
        self.deferred = snap["deferred"]
        self._deferred_policies = snap["deferred_policies"]
        self.promoted_via = snap["promoted_via"]
        self.interactions = snap["interactions"]
        self.revoked = snap["revoked"]
        self._artifact_policies = snap["artifact_policies"]

    def _commit(self, mutation: Mutation, detail: dict, rng: random.Random, base_config: dict) -> Decision:
        snap = self._snapshot_lifecycle()
        self._ledger_buffer = []
        try:
            self._admit_committed(mutation)
            events = self._after_commit(base_config, rng)
            after_ledger = self._ledger_buffer
        except BaseException:
            self._ledger_buffer = None
            self._restore_lifecycle(snap)
            raise
        self._ledger_buffer = None
        decision = self._record(mutation, Verdict.COMMIT, detail, rng, pre_commit_snap=snap)
        if decision.verdict == Verdict.COMMIT:
            if self.ledger_read_only and after_ledger and self.last_fragment is not None:
                self.last_fragment["events"].extend(after_ledger)
            elif self.ledger_path and not self.ledger_read_only and after_ledger:
                with ledger_lock(self.ledger_path):
                    for ev in after_ledger:
                        _append(self.ledger_path, ev)
            if events:
                decision.detail["lifecycle"] = events
        self.surface.flush()
        return decision

    def _scope_corrected(self, mutation: Mutation, corrected: dict, detail: dict, rng, base_config: dict) -> Decision:
        narrowed = corrected["narrowed"]
        detail["narrowed_scope"] = to_jsonable(narrowed.scope_ast)
        detail["heterogeneity"] = {
            "diff_in": corrected["m_in"].diff,
            "n_in": corrected["m_in"].n,
            "diff_out": corrected["m_out"].diff,
            "n_out": corrected["m_out"].n,
        }
        if corrected.get("guardrails") is not None:
            detail["guardrails"] = corrected["guardrails"]
        snap = self._snapshot_lifecycle()
        self._ledger_buffer = []
        try:
            self._admit_committed(narrowed)
            events = self._after_commit(base_config, rng)
            after_ledger = self._ledger_buffer
        except BaseException:
            self._ledger_buffer = None
            self._restore_lifecycle(snap)
            raise
        self._ledger_buffer = None
        decision = self._record(
            narrowed, Verdict.SCOPE_CORRECT, detail, rng, original=mutation, pre_commit_snap=snap
        )
        if decision.verdict == Verdict.SCOPE_CORRECT:
            if self.ledger_read_only and after_ledger and self.last_fragment is not None:
                self.last_fragment["events"].extend(after_ledger)
            elif self.ledger_path and not self.ledger_read_only and after_ledger:
                with ledger_lock(self.ledger_path):
                    for ev in after_ledger:
                        _append(self.ledger_path, ev)
            if events:
                decision.detail["lifecycle"] = events
        self.surface.flush()
        return decision

    def _publish_non_commit(
        self, mutation: Mutation, verdict: Verdict, detail: dict[str, Any]
    ) -> None:
        """Apply REJECT or non-exhausted ABSTAIN_WITH_RECORD to in-memory
        lifecycle state only after any ledger alpha check has succeeded, so a
        budget-denied retry never erases prior state for the same ID."""
        if verdict == Verdict.REJECT:
            self._rejected.add(mutation.id)
            self.deferred = [d for d in self.deferred if d[0].id != mutation.id]
            self._deferred_policies.pop(mutation.id, None)
        elif (
            verdict == Verdict.ABSTAIN_WITH_RECORD
            and detail.get("reason") not in NON_DEFERABLE_REASONS
        ):
            for idx, entry in enumerate(self.deferred):
                if entry[0].id == mutation.id:
                    self.deferred[idx] = [mutation, 0]
                    break
            else:
                self.deferred.append([mutation, 0])
            self._deferred_policies[mutation.id] = self._current_policy()

    def _record(
        self,
        mutation: Mutation,
        verdict: Verdict,
        detail: dict,
        rng: random.Random,
        original: Mutation | None = None,
        pre_commit_snap: dict[str, Any] | None = None,
    ) -> Decision:
        pending_alpha = self._pending_alpha
        self._pending_alpha = []
        self.surface.flush()
        if self.ledger_path and not self.ledger_read_only:
            with ledger_lock(self.ledger_path):
                fam = mutation.family_name
                if self.multiplicity == "saffron" and self.strict_panel_disjoint:
                    panel_ids_rec = (detail.get("panel") or {}).get("task_ids")
                    if panel_ids_rec:
                        live_for_overlap = read_ledger(self.ledger_path)
                        live_overlap = check_panel_overlap(live_for_overlap, fam, panel_ids_rec)
                        if live_overlap is not None:
                            if pre_commit_snap is not None:
                                self._restore_lifecycle(pre_commit_snap)
                            self._pools.pop(fam, None)
                            self._ledger_fdr_snapshot = live_for_overlap
                            raise InputError(
                                f"panel overlap detected for family {fam!r} under SAFFRON: "
                                f"{live_overlap['max_overlap_tasks']} shared tasks "
                                f"({live_overlap['max_overlap_ratio'] * 100:.1f}%) across "
                                f"{live_overlap['overlapping_entries']} prior entries "
                                f"({', '.join(live_overlap['overlapping_artifacts'][:5])}); "
                                "use disjoint panels per PR or switch to --multiplicity e-lond / alpha-pool"
                            )
                if pending_alpha:
                    fdr_evs = [ev for ev in pending_alpha if ev.get("event") == "fdr_step"]
                    if fdr_evs:
                        live_events = read_ledger(self.ledger_path)
                        try:
                            live_pool, rec_t = rebuild_fdr_pool(
                                live_events, fam, self.multiplicity, self.alpha
                            )
                        except InputError:
                            if pre_commit_snap is not None:
                                self._restore_lifecycle(pre_commit_snap)
                            self._pools.pop(fam, None)
                            self._ledger_fdr_snapshot = live_events
                            raise
                        ok_fdr, fdr_info = validate_and_apply_fdr_steps(
                            live_pool, rec_t, fdr_evs
                        )
                        pool = self._pools.get(fam)
                        if isinstance(pool, OnlineFDRPool | ELOND):
                            pool.restore(live_pool.snapshot())
                        if not ok_fdr:
                            if pre_commit_snap is not None:
                                self._restore_lifecycle(pre_commit_snap)
                            verdict = Verdict.ABSTAIN_WITH_RECORD
                            detail = {"family": fam, **fdr_info}
                            pending_alpha = []
                        else:
                            upd_steps = list(fdr_info.get("updated_steps") or fdr_evs)
                            upd_iter = iter(upd_steps)
                            pending_alpha = [
                                next(upd_iter) if ev.get("event") == "fdr_step" else ev
                                for ev in pending_alpha
                            ]
                            if upd_steps:
                                last_step = upd_steps[-1]
                                merged_a = float(last_step["alpha"])
                                frag_a = float(
                                    last_step.get("alpha_fragment", detail.get("alpha", merged_a))
                                )
                                detail["alpha"] = round(merged_a, 6)
                                detail["fdr_hat"] = last_step.get("fdr_hat")
                                detail["fdr_step_index"] = last_step.get("step")
                                if abs(merged_a - frag_a) > 1e-12:
                                    detail["alpha_fragment"] = round(frag_a, 6)
                                    detail["alpha_recomputed_on_merge"] = True
                                    if "ci" in detail:
                                        detail["ci_fragment"] = detail.pop("ci")
                                    if "ci_level" in detail:
                                        detail["ci_level_fragment"] = detail.pop("ci_level")
                                    detail.pop("ci95", None)
                    else:
                        st = pools_from_ledger(self.ledger_path).get(fam)
                        live_spent = st["spent"] if st is not None else 0.0
                        # Replay the full pending spend/refund trace against the
                        # latest ledger balance so concurrent multi-look admissions
                        # can never overspend the family budget.
                        sim_spent = live_spent
                        fits = True
                        for ev in pending_alpha:
                            alpha_ev = float(ev["alpha"])
                            if ev["event"] == "look_spend":
                                if self.wealth - sim_spent < alpha_ev - 1e-12:
                                    fits = False
                                    break
                                sim_spent += alpha_ev
                            elif ev["event"] == "look_refund":
                                sim_spent = max(0.0, sim_spent - alpha_ev)
                        if not fits:
                            # A concurrent process consumed budget while we measured.
                            pool = self._pools.get(fam)
                            if isinstance(pool, AlphaPool):
                                pool._spent = live_spent
                                pool._look_index = st["looks"] if st is not None else 0
                            if pre_commit_snap is not None:
                                self._restore_lifecycle(pre_commit_snap)
                            verdict = Verdict.ABSTAIN_WITH_RECORD
                            detail = {"reason": "family_budget_exhausted", "family": fam}
                            pending_alpha = []
                self._publish_non_commit(mutation, verdict, detail)
                for ev in pending_alpha:
                    _append(self.ledger_path, ev)
                detail["state_after"] = self.artifact_state(mutation.id)["state"].value
                event: dict[str, Any] = {
                    "event": "verdict",
                    "artifact": mutation.to_dict(),
                    "verdict": verdict.value,
                    "detail": detail,
                    "declared_scope": (original or mutation).scope_text,
                    "episodes": self.surface.episodes,
                }
                if verdict in (
                    Verdict.COMMIT,
                    Verdict.SCOPE_CORRECT,
                    Verdict.ABSTAIN_WITH_RECORD,
                ):
                    event["policy"] = self._current_policy()
                _append(self.ledger_path, event)
                self._in_memory_verdicts.append(event)
        else:
            self._publish_non_commit(mutation, verdict, detail)
            detail["state_after"] = self.artifact_state(mutation.id)["state"].value
            if self.ledger_read_only:
                detail["provisional"] = True
            event_ro: dict[str, Any] = {
                "event": "verdict",
                "artifact": mutation.to_dict(),
                "verdict": verdict.value,
                "detail": {k: v for k, v in detail.items() if k != "provisional"},
                "declared_scope": (original or mutation).scope_text,
                "episodes": self.surface.episodes,
            }
            if verdict in (
                Verdict.COMMIT,
                Verdict.SCOPE_CORRECT,
                Verdict.ABSTAIN_WITH_RECORD,
            ):
                event_ro["policy"] = self._current_policy()
            self.last_fragment = build_fragment(
                mutation_id=mutation.id,
                family=mutation.family_name,
                wealth=self.wealth,
                events=[*pending_alpha, event_ro],
            )
            self.fragments.append(self.last_fragment)
            self._in_memory_verdicts.append(event_ro)
        return Decision(artifact_id=mutation.id, verdict=verdict, detail=detail)

    # ---- lifecycle: re-audit committed mutations ------------------------------

    def audit(
        self,
        base_config: dict,
        tasks: list[Task] | None = None,
        *,
        artifact_ids: Sequence[str] | None = None,
        multi_metric_results: Mapping[str, Mapping[str, PairedResult]] | None = None,
        multi_metric_meta_pairs: Mapping[str, list[tuple[str, Mapping[str, Any], Mapping[str, Any]]]] | None = None,
    ) -> list[Decision]:
        """Re-measure every committed mutation's marginal effect (committed set
        vs committed-minus-it) on its region, judged under the admission policy
        stored in the ledger (falling back to the current Gate policy with a
        warning for older ledger entries). Measured harm or guardrail breach
        revokes; a starved region keeps but records.

        Pass `artifact_ids` to re-audit a subset of committed artifacts (e.g.
        when one ledger holds commits admitted under different score bounds)
        while still measuring each artifact against the full committed stack.

        On mixed ledgers containing multi-metric commits:
        - If `multi_metric_results` supplies paired results for a multi-metric
          artifact, routes it directly to `audit_multi_metric()`.
        - Otherwise emits a loud warning on stderr and returns an explicit
          `ABSTAIN_WITH_RECORD` decision (`status='unaudited_multi_metric'`)
          instead of silently skipping it or crashing single-metric audits."""
        pool = tasks or self.dev.items
        if artifact_ids is not None:
            wanted = {str(aid) for aid in artifact_ids}
            committed_by_id = {m.id: m for m in self.committed}
            missing = sorted(wanted - set(committed_by_id))
            if missing:
                raise InputError(
                    f"artifact(s) not currently committed in ledger: {', '.join(repr(x) for x in missing)}"
                )
            targets = [m for m in list(self.committed) if m.id in wanted]
        else:
            targets = list(self.committed)
        gate_bounds = self.bounds if self.bounds is not None else (0.0, 1.0)
        for m in targets:
            stored = self._artifact_policies.get(m.id)
            if stored is None or str(stored.get("mode", "superiority")) == "multi_metric":
                continue
            expected_bounds = (
                parse_bounds(stored["bounds"]) if stored.get("bounds") is not None else (0.0, 1.0)
            )
            if expected_bounds != gate_bounds:
                raise InputError(
                    f"artifact {m.id!r} was admitted with score bounds "
                    f"[{expected_bounds[0]:g}, {expected_bounds[1]:g}], but audit Gate is "
                    f"configured with [{gate_bounds[0]:g}, {gate_bounds[1]:g}]; "
                    f"pass bounds={expected_bounds} (--bounds {expected_bounds[0]:g}:{expected_bounds[1]:g}) "
                    "or pass artifact_ids=[...] (--artifact ID) to audit a subset with matching bounds"
                )
        decisions: list[Decision] = []
        for m in targets:
            rng = self._rng(f"reaudit-{m.id}")
            others = [c for c in self.committed if c is not m]
            stored = self._artifact_policies.get(m.id)
            fallback = stored is None
            if stored is not None:
                pol_mode = str(stored.get("mode", "superiority"))
                if pol_mode == "multi_metric":
                    metric_names = [
                        str(sp.get("name", "?")) for sp in (stored.get("metrics") or ())
                    ]
                    if (
                        self.ledger_path
                        and multi_metric_results is not None
                        and m.id in multi_metric_results
                    ):
                        from .multimetric import audit_multi_metric

                        mm_meta = (
                            multi_metric_meta_pairs.get(m.id, ())
                            if multi_metric_meta_pairs is not None
                            else ()
                        )
                        d_mm = audit_multi_metric(
                            self.ledger_path,
                            m.id,
                            multi_metric_results[m.id],
                            alpha=self.alpha,
                            min_n=self.min_n,
                            meta_pairs=mm_meta,
                            ledger_read_only=self.ledger_read_only,
                        )
                        if d_mm.detail.get("status") == "revoked":
                            self.committed = [c for c in self.committed if c.id != m.id]
                            if m.id not in self.revoked:
                                self.revoked.append(m.id)
                        decisions.append(d_mm)
                        continue
                    warn_msg = (
                        f"artifact {m.id!r} was committed under a multi-metric policy "
                        f"({stored.get('metric_policy', 'iut')}: {metric_names}) and was NOT "
                        "audited; pass multi_metric_results={...} to Gate.audit() or run "
                        "audit_multi_metric() / audit_multi_metric_runs()"
                    )
                    print(f"gateadapt: warning: {warn_msg}", file=sys.stderr)
                    decisions.append(
                        Decision(
                            artifact_id=m.id,
                            verdict=Verdict.ABSTAIN_WITH_RECORD,
                            detail={
                                "status": "unaudited_multi_metric",
                                "mode": "multi_metric",
                                "metric_policy": stored.get("metric_policy", "iut"),
                                "metrics": metric_names,
                                "warning": warn_msg,
                                "state_after": self.artifact_state(m.id)["state"].value,
                            },
                        )
                    )
                    continue
                pol_bounds = (
                    parse_bounds(stored["bounds"])
                    if stored.get("bounds") is not None
                    else None
                )
                pol_span = (pol_bounds[1] - pol_bounds[0]) if pol_bounds is not None else 1.0
                pol_margin_raw = float(stored.get("margin", 0.02 * pol_span))
                pol_margin_norm = pol_margin_raw / pol_span
                pol_gr = Guardrails.from_dict(stored.get("guardrails"))
            else:
                pol_mode = self.mode
                pol_bounds = self.bounds
                pol_span = self._bounds_span
                pol_margin_norm = self.margin
                pol_margin_raw = self.margin * pol_span
                pol_gr = self.guardrails
                print(
                    f"gateadapt: warning: artifact {m.id!r} has no stored admission policy "
                    f"in ledger; falling back to Gate policy (mode={pol_mode})",
                    file=sys.stderr,
                )

            res, meta_pairs = self._region_measure_with_meta(
                pool, base_config, others, m, m.fires, rng
            )
            gr = (
                evaluate_guardrails(pol_gr, meta_pairs, stage="audit")
                if res.n > 0
                else None
            )
            detail: dict[str, Any] = {
                "n": res.n,
                "diff": res.diff * pol_span,
                "wins": res.wins,
                "losses": res.losses,
                "p": res.p,
                "mode": pol_mode,
            }
            if pol_bounds is not None:
                detail["bounds"] = [pol_bounds[0], pol_bounds[1]]
            if fallback:
                detail["policy_fallback"] = True
            if pol_mode == "non_inferior":
                ci_ni = res.non_inferiority_ci(level=1 - self.alpha)
                detail["margin"] = pol_margin_raw
                detail["ci"] = [ci_ni[0] * pol_span, ci_ni[1] * pol_span]
                detail["ci_level"] = 1 - self.alpha
                detail["p"] = non_inferiority_p(res, pol_margin_norm)
                detail["revoke_rule"] = (
                    f"ci_lo < -{pol_margin_raw:g} at {(1 - self.alpha) * 100:g}% level"
                )
            else:
                detail["revoke_rule"] = f"diff <= -{_HARM_FLOOR * pol_span:g} and p < {self.alpha}"
            if gr is not None:
                detail["guardrails"] = gr

            if gr is not None and not gr["passed"]:
                self._revoke(m, "guardrail_violation", {"guardrails": gr})
                detail["status"] = "revoked"
                detail["caught_by"] = "guardrails"
            elif res.n < self.min_n:
                detail["status"] = "kept_scope_starved"
            elif pol_mode == "non_inferior":
                if ci_ni[0] < -pol_margin_norm:
                    self._revoke(
                        m,
                        "ni_margin_breach",
                        {
                            "diff": res.diff * pol_span,
                            "ci_lo": ci_ni[0] * pol_span,
                            "margin": pol_margin_raw,
                        },
                    )
                    detail["status"] = "revoked"
                else:
                    detail["status"] = "kept"
            elif _harm(res, self.alpha):
                self._revoke(m, "drift_harm", {"diff": res.diff * pol_span})
                detail["status"] = "revoked"
            else:
                detail["status"] = "kept"
            detail["state_after"] = self.artifact_state(m.id)["state"].value
            if self.ledger_read_only:
                detail["provisional"] = True
            elif self.ledger_path:
                append_event(
                    self.ledger_path,
                    {
                        "event": "reaudit",
                        "artifact_id": m.id,
                        "verdict": detail["status"],
                        "detail": detail,
                    },
                )
            decisions.append(
                Decision(
                    artifact_id=m.id,
                    verdict=Verdict.REJECT if detail["status"] == "revoked" else Verdict.COMMIT,
                    detail=detail,
                )
            )
        if any(d.detail.get("status") == "revoked" for d in decisions):
            # a revoked partner can orphan a conditional artifact; for filtered
            # audits restrict pairwise probing to pairs entirely within the
            # selection while running orphan cleanup across the full committed set
            sel = {m.id for m in targets} if artifact_ids is not None else None
            post_evs = self._lifecycle_probe(
                base_config, self._rng("post-audit"), selected_ids=sel
            )
            for ev in post_evs:
                if ev["event"] == "revoke":
                    rev_detail: dict[str, Any] = {
                        "status": "revoked",
                        "state_after": LifecycleState.REVOKED.value,
                        "reason": ev["reason"],
                        **(ev.get("detail") or {}),
                    }
                    if self.ledger_read_only:
                        rev_detail["provisional"] = True
                    decisions.append(
                        Decision(
                            artifact_id=ev["artifact_id"],
                            verdict=Verdict.REJECT,
                            detail=rev_detail,
                        )
                    )
        self.surface.flush()
        return decisions

    def audit_report(self, base_config: dict) -> dict[str, Any]:
        """Committed set vs unmutated base, on the frozen audit deck.
        Never touches admission."""
        if self.audit_deck is None or not self.committed:
            return {"n": 0, "diff": 0.0}
        rng = self._rng("audit-report")
        res = self._measure(
            self.audit_deck.items,
            lambda t: dict(base_config),
            lambda t: effective_config(base_config, self.committed, t),
            rng,
        )
        return {
            "n": res.n,
            "diff": res.diff,
            "diff_se": res.diff_se,
            "wins": res.wins,
            "losses": res.losses,
            "p": res.p,
        }
