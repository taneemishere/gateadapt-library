"""ledger.jsonl: one append-only line per gate event, verdicts, re-audits,
revocations. The ledger is the public record: every committed artifact
carries its evidence, and a revoked artifact stays visible (revocation is
an event, not a deletion).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .errors import InputError
from .models import Mutation


@contextmanager
def ledger_lock(path: str | Path) -> Iterator[None]:
    """Exclusive cross-process lock on a ledger (a sidecar `.lock` file).

    Holding it across read-then-append makes the pair a transaction, which
    is what keeps two concurrent admits from both spending the last share
    of a family's alpha budget. Not reentrant: inside the lock, write with
    `_append`, not `append_event`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p.with_name(p.name + ".lock"), "a+b") as fh:
        try:
            import fcntl
        except ImportError:  # Windows
            import msvcrt

            fh.seek(0)
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    continue  # LK_LOCK gives up after ~10s; keep waiting
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _append(path: str | Path, event: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    event = {"ts": round(time.time(), 3), **event}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=False) + "\n")


def append_event(path: str | Path, event: dict[str, Any]) -> None:
    with ledger_lock(path):
        _append(path, event)


def read_ledger(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    events = []
    for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except ValueError as e:
            # the ledger is the record; never guess past a damaged line
            raise InputError(f"ledger {p}:{ln} is not valid JSON ({e})") from e
    return events


def committed_from_ledger(path: str | Path) -> list[Mutation]:
    """Rebuild the live committed set: COMMIT/SCOPE_CORRECT artifacts that
    were never revoked. Only serializable artifacts rebuild, callable
    scopes/apply can't round-trip a file."""
    committed: dict[str, Mutation] = {}
    order: list[str] = []
    for ev in read_ledger(path):
        kind = ev.get("event")
        if kind == "verdict":
            verdict = ev.get("verdict")
            art = ev.get("artifact") or {}
            if verdict in ("commit", "scope_correct") and art.get("serializable", True):
                m = Mutation.from_dict(art)
                if verdict == "scope_correct":
                    narrowed = (ev.get("detail") or {}).get("narrowed_scope")
                    if narrowed:
                        from .scope import from_jsonable

                        m = m.with_scope(from_jsonable(narrowed))
                if m.id not in committed:
                    order.append(m.id)
                committed[m.id] = m
            # a reject verdict never un-commits: it judged a candidate, not the
            # committed set. Only an explicit revoke event removes an artifact
        elif kind == "revoke":
            committed.pop(ev.get("artifact_id", ""), None)
    return [committed[i] for i in order if i in committed]


def pools_from_ledger(path: str | Path) -> dict[str, dict[str, Any]]:
    """Rebuild per-family pool state (spent wealth, look count) from the
    ledger's look_spend/look_refund events, so multiplicity control carries
    across processes and CI runs, the same way the committed set does."""
    pools: dict[str, dict[str, Any]] = {}
    for ev in read_ledger(path):
        kind = ev.get("event")
        if kind not in ("look_spend", "look_refund"):
            continue
        st = pools.setdefault(ev["family"], {"spent": 0.0, "looks": 0})
        if kind == "look_spend":
            st["spent"] += float(ev["alpha"])
            st["looks"] += 1
        else:
            st["spent"] = max(0.0, st["spent"] - float(ev["alpha"]))
    return pools


def fdr_steps_from_ledger(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Rebuild per-family online FDR step history (`fdr_step` events) from the
    ledger so SAFFRON state carries across processes and CI runs."""
    steps: dict[str, list[dict[str, Any]]] = {}
    for ev in read_ledger(path):
        if ev.get("event") != "fdr_step":
            continue
        fam = str(ev.get("family", ""))
        if not fam:
            continue
        steps.setdefault(fam, []).append(
            {
                "algorithm": str(ev.get("algorithm", "saffron")),
                "alpha": float(ev.get("alpha", 0.0)),
                "p": float(ev.get("p", 1.0)),
                "discovered": bool(ev.get("discovered", False)),
                "target_alpha": float(ev.get("target_alpha", 0.05)),
                "scope_corrected": bool(ev.get("scope_corrected", False)),
            }
        )
    return steps


def rebuild_fdr_pool(
    events: Sequence[dict[str, Any]],
    family: str,
    algorithm: str,
    target_alpha: float,
) -> tuple[Any, float | None]:
    """Authoritative online-FDR pool reconstruction shared by Gate and
    `merge_fragments`.

    Returns `(pool, recorded_target_alpha)` where `recorded_target_alpha` is
    `None` if the family has no prior `fdr_step` events for `algorithm`.
    Raises `InputError` if recorded history for `(family, algorithm)` used a
    different `target_alpha` (changing `--alpha` mid-stream would rewrite
    past discovery thresholds).
    """
    from .multiplicity import ADDIS, SAFFRON

    fam_steps = [
        ev
        for ev in events
        if ev.get("event") == "fdr_step"
        and str(ev.get("family", "")) == family
        and str(ev.get("algorithm", "saffron")) == algorithm
    ]
    recorded_target: float | None = None
    if fam_steps:
        recorded_target = float(fam_steps[0].get("target_alpha", target_alpha))
        if abs(recorded_target - float(target_alpha)) > 1e-12:
            raise InputError(
                f"family {family!r} ({algorithm}) already recorded at target alpha "
                f"{recorded_target:g}; cannot switch to {float(target_alpha):g} "
                "(keep --alpha fixed for this family or start a new --family)"
            )
    eff_target = recorded_target if recorded_target is not None else float(target_alpha)
    pool = ADDIS(alpha=eff_target) if algorithm == "addis" else SAFFRON(alpha=eff_target)
    for ev in fam_steps:
        ev_target = float(ev.get("target_alpha", eff_target))
        if abs(ev_target - eff_target) > 1e-12:
            raise InputError(
                f"ledger has inconsistent target_alpha values for family {family!r} "
                f"({eff_target:g} vs {ev_target:g})"
            )
        pool.observe(float(ev.get("p", 1.0)), discovered=bool(ev.get("discovered", False)))
    return pool, recorded_target


def validate_and_apply_fdr_steps(
    pool: Any,
    recorded_target: float | None,
    fdr_events: Sequence[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """Replay pending `fdr_step` events against `pool` atomically.

    Shared by both writable-ledger publication (`Gate._record`) and cross-PR
    `merge_fragments`. Refuses if:
    - a step's `target_alpha` disagrees with the family's recorded target;
    - a `scope_corrected` step's authoritative `alpha_now` dropped below the
      threshold `alpha` it was evaluated at (subgroup + gap tests need fresh
      re-evaluation); or
    - a `discovered=True` step's `p` no longer clears `alpha_now`.
    """
    snap = pool.snapshot()
    eff_target = recorded_target if recorded_target is not None else float(pool.alpha)
    for ev in fdr_events:
        algo = str(ev.get("algorithm", "saffron"))
        ev_target = float(ev.get("target_alpha", eff_target))
        if abs(ev_target - eff_target) > 1e-12:
            pool.restore(snap)
            return False, {
                "reason": "fdr_target_mismatch",
                "algorithm": algo,
                "expected_alpha": eff_target,
                "fragment_alpha": ev_target,
            }
        alpha_now = pool.peek_alpha()
        alpha_ev = float(ev.get("alpha", 0.0))
        p_ev = float(ev.get("p", 1.0))
        disc_ev = bool(ev.get("discovered", False))
        scope_corr = bool(ev.get("scope_corrected", False))
        if scope_corr and alpha_now < alpha_ev - 1e-12:
            pool.restore(snap)
            return False, {
                "reason": "fdr_level_changed",
                "algorithm": algo,
                "p": round(p_ev, 6),
                "alpha_fragment": round(alpha_ev, 6),
                "alpha_now": round(alpha_now, 6),
                "scope_corrected": True,
            }
        if disc_ev and p_ev > alpha_now + 1e-12:
            pool.restore(snap)
            return False, {
                "reason": "fdr_level_changed",
                "algorithm": algo,
                "p": round(p_ev, 6),
                "alpha_fragment": round(alpha_ev, 6),
                "alpha_now": round(alpha_now, 6),
            }
        pool.observe(p_ev, discovered=disc_ev)
    return True, {}


def policies_from_ledger(path: str | Path) -> dict[str, dict[str, Any]]:
    """Rebuild the admission policy stored for each currently committed
    artifact (mode, margin, guardrails). Old ledger entries without a stored
    policy are omitted so `Gate.audit()` knows to fall back with a warning."""
    policies: dict[str, dict[str, Any]] = {}
    for ev in read_ledger(path):
        kind = ev.get("event")
        if kind == "verdict":
            verdict = ev.get("verdict")
            art = ev.get("artifact") or {}
            aid = art.get("id", "")
            if verdict in ("commit", "scope_correct") and aid:
                pol = ev.get("policy")
                if isinstance(pol, dict):
                    policies[aid] = pol
                else:
                    policies.pop(aid, None)
        elif kind == "revoke":
            policies.pop(ev.get("artifact_id", ""), None)
    return policies


NON_DEFERABLE_REASONS: frozenset[str] = frozenset(
    {"family_budget_exhausted", "fdr_level_changed", "fdr_target_mismatch"}
)


def lifecycle_from_ledger(path: str | Path) -> dict[str, Any]:
    """Rebuild the G3 lifecycle sets the way committed_from_ledger rebuilds
    the committed set: promoted partners, recorded interactions, revocations,
    rejected ids, and artifacts still deferred awaiting a partner, with the
    retry count their deferred_retry events recorded."""
    out: dict[str, Any] = {
        "revoked": [],
        "promoted_via": {},
        "interactions": [],
        "rejected": set(),
        "deferred": [],
        "deferred_policies": {},
    }
    deferred: dict[str, list] = {}
    deferred_policies: dict[str, dict[str, Any]] = {}
    for ev in read_ledger(path):
        kind = ev.get("event")
        if kind == "verdict":
            art = ev.get("artifact") or {}
            aid = art.get("id", "")
            det = ev.get("detail") or {}
            verdict = ev.get("verdict")
            if verdict in ("commit", "scope_correct"):
                deferred.pop(aid, None)
                deferred_policies.pop(aid, None)
                if det.get("via_deferred") and det.get("partner"):
                    out["promoted_via"][aid] = det["partner"]
            elif verdict == "reject":
                if aid:
                    out["rejected"].add(aid)
                deferred.pop(aid, None)
                deferred_policies.pop(aid, None)
            elif verdict == "abstain_with_record":
                if (
                    aid
                    and art.get("serializable", True)
                    and det.get("reason") not in NON_DEFERABLE_REASONS
                ):
                    deferred[aid] = [Mutation.from_dict(art), 0]
                    pol = ev.get("policy")
                    if isinstance(pol, dict):
                        deferred_policies[aid] = pol
                    else:
                        deferred_policies.pop(aid, None)
        elif kind == "revoke":
            aid = ev.get("artifact_id", "")
            if aid not in out["revoked"]:
                out["revoked"].append(aid)
            deferred.pop(aid, None)
            deferred_policies.pop(aid, None)
        elif kind == "deferred_retry":
            entry = deferred.get(ev.get("artifact_id", ""))
            if entry is not None:
                entry[1] += 1
        elif kind == "interaction":
            pair = ev.get("pair")
            if pair and pair not in out["interactions"]:
                out["interactions"].append(pair)
    out["deferred"] = list(deferred.values())
    out["deferred_policies"] = deferred_policies
    return out


# ---------------------------------------------------------------------------
# Cross-PR ledger fragments (keyed by PR number + mutation ID, replayed on main)
# ---------------------------------------------------------------------------

FRAGMENT_SCHEMA_VERSION = 1


def _validate_pr_number(pr_number: int | str) -> int:
    if isinstance(pr_number, bool):
        raise InputError(f"pr_number must be a positive integer, got {pr_number!r}")
    try:
        num = int(str(pr_number).strip())
    except ValueError as e:
        raise InputError(f"pr_number must be a positive integer, got {pr_number!r}") from e
    if num <= 0:
        raise InputError(f"pr_number must be a positive integer, got {pr_number!r}")
    return num


def fragment_key(pr_number: int | str, mutation_id: str) -> str:
    """Stable identity for a PR ledger fragment: PR number + mutation ID
    (never commit SHA, which changes on rebase or force-push)."""
    num = _validate_pr_number(pr_number)
    if not isinstance(mutation_id, str) or not mutation_id.strip():
        raise InputError(f"mutation_id must be a non-empty string, got {mutation_id!r}")
    return f"pr-{num}:{mutation_id}"


def fragment_filename(pr_number: int | str, mutation_id: str) -> str:
    """Deterministic, filesystem-safe filename for a PR fragment keyed by
    PR number + mutation ID. Rebasing or force-pushing the same PR overwrites
    the same fragment file instead of creating duplicates."""
    num = _validate_pr_number(pr_number)
    if not isinstance(mutation_id, str) or not mutation_id.strip():
        raise InputError(f"mutation_id must be a non-empty string, got {mutation_id!r}")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", mutation_id.strip()).strip("._-") or "mut"
    slug = slug[:40]
    digest = hashlib.sha256(mutation_id.encode("utf-8")).hexdigest()[:8]
    return f"pr-{num}-{slug}-{digest}.json"


def build_fragment(
    *,
    mutation_id: str,
    family: str,
    wealth: float,
    events: list[dict[str, Any]],
    pr_number: int | str | None = None,
) -> dict[str, Any]:
    """Construct a deterministic, serializable cross-PR ledger fragment."""
    frag: dict[str, Any] = {
        "schema_version": FRAGMENT_SCHEMA_VERSION,
        "mutation_id": mutation_id,
        "family": family,
        "wealth": float(wealth),
        "events": events,
    }
    if pr_number is not None:
        num = _validate_pr_number(pr_number)
        frag["pr_number"] = num
        frag["fragment_key"] = fragment_key(num, mutation_id)
    return frag


def write_fragment(
    dest: str | Path,
    fragment: dict[str, Any],
    *,
    is_dir: bool = False,
) -> Path:
    """Write a PR ledger fragment JSON to a file path or auto-named inside a directory.
    Always requires canonical PR number + mutation ID identity."""
    pr_raw = fragment.get("pr_number")
    if pr_raw is None:
        raise InputError("--pr-number is required for all PR ledger fragments")
    pr_num = _validate_pr_number(pr_raw)
    mid = str(fragment.get("mutation_id", ""))
    fkey = fragment_key(pr_num, mid)
    frag_out = {**fragment, "pr_number": pr_num, "fragment_key": fkey}
    p = Path(dest)
    if is_dir or (p.exists() and p.is_dir()):
        p.mkdir(parents=True, exist_ok=True)
        out_path = p / fragment_filename(pr_num, mid)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        out_path = p
    out_path.write_text(json.dumps(frag_out, indent=2) + "\n", encoding="utf-8")
    return out_path


def read_fragment(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"fragment {p}: no such file")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise InputError(f"fragment {p}: invalid JSON ({e})") from e
    if not isinstance(data, dict):
        raise InputError(f"fragment {p}: expected a JSON object")
    if data.get("schema_version") != FRAGMENT_SCHEMA_VERSION:
        raise InputError(
            f"fragment {p}: unsupported schema_version {data.get('schema_version')!r}"
        )
    if data.get("pr_number") is None:
        raise InputError(f"fragment {p}: missing required 'pr_number'")
    pr_num = _validate_pr_number(data["pr_number"])
    mid = data.get("mutation_id")
    if not isinstance(mid, str) or not mid.strip():
        raise InputError(f"fragment {p}: missing required 'mutation_id'")
    expected_key = fragment_key(pr_num, mid)
    if data.get("fragment_key") is not None and data["fragment_key"] != expected_key:
        raise InputError(
            f"fragment {p}: fragment_key {data['fragment_key']!r} does not match {expected_key!r}"
        )
    data = {**data, "pr_number": pr_num, "fragment_key": expected_key}
    if not isinstance(data.get("events"), list):
        raise InputError(f"fragment {p}: missing 'events' list")
    if not isinstance(data.get("family"), str) or not data["family"]:
        raise InputError(f"fragment {p}: missing 'family'")
    if "wealth" not in data:
        raise InputError(f"fragment {p}: missing 'wealth'")
    try:
        w = float(data["wealth"])
    except (TypeError, ValueError) as e:
        raise InputError(f"fragment {p}: invalid 'wealth' ({data['wealth']!r})") from e
    if w <= 0.0:
        raise InputError(f"fragment {p}: 'wealth' must be > 0, got {w}")
    return data


def _expand_fragment_paths(sources: Sequence[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for src in sources:
        p = Path(src)
        if p.is_dir():
            dir_files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix == ".json")
            if len(dir_files) > 1:
                raise InputError(
                    f"fragment directory {p} contains {len(dir_files)} fragments without an "
                    "authoritative merge order; pass explicit fragment paths in merge order"
                )
            paths.extend(dir_files)
        elif p.is_file():
            paths.append(p)
        else:
            raise InputError(f"fragment path not found: {p}")
    return paths


def merge_fragments(
    ledger_path: str | Path,
    sources: Sequence[str | Path],
    *,
    wealth: float | None = None,
    delete_merged: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Replay PR ledger fragments into `ledger_path` in merge order under
    `ledger_lock`.

    Two PRs evaluated in read-only mode against the same main ledger can both
    see the same remaining alpha. Replaying fragments in merge order catches
    that race: if a fragment's spend/refund trace no longer fits the remaining
    family budget, it is REFUSED without writing any of its events.
    """
    frag_paths = _expand_fragment_paths(sources)
    loaded = [(fp, read_fragment(fp)) for fp in frag_paths]

    merged: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    with ledger_lock(ledger_path):
        existing_events = read_ledger(ledger_path)
        already_keys: set[str] = {
            str(ev["fragment_key"])
            for ev in existing_events
            if ev.get("fragment_key")
        }
        pools: dict[str, dict[str, Any]] = {}
        fdr_pools: dict[tuple[str, str], tuple[Any, float | None]] = {}

        def _get_fdr_pool(family: str, algo: str, target_alpha: float) -> tuple[Any, float | None]:
            key = (family, algo)
            if key not in fdr_pools:
                from .multiplicity import ADDIS, SAFFRON

                p_obj = ADDIS(alpha=target_alpha) if algo == "addis" else SAFFRON(alpha=target_alpha)
                fdr_pools[key] = (p_obj, None)
            return fdr_pools[key]

        for ev in existing_events:
            kind = ev.get("event")
            if kind in ("look_spend", "look_refund"):
                st = pools.setdefault(ev["family"], {"spent": 0.0, "looks": 0})
                if kind == "look_spend":
                    st["spent"] += float(ev["alpha"])
                    st["looks"] += 1
                else:
                    st["spent"] = max(0.0, st["spent"] - float(ev["alpha"]))
            elif kind == "fdr_step":
                fam_ev = str(ev["family"])
                algo = str(ev.get("algorithm", "saffron"))
                t_alpha = float(ev.get("target_alpha", 0.05))
                fp_obj, rec_t = _get_fdr_pool(fam_ev, algo, t_alpha)
                if rec_t is None:
                    fdr_pools[(fam_ev, algo)] = (fp_obj, t_alpha)
                fp_obj.observe(float(ev.get("p", 1.0)), discovered=bool(ev.get("discovered", False)))

        for fp, frag in loaded:
            fam = frag["family"]
            mid = str(frag.get("mutation_id", ""))
            pr_num = frag.get("pr_number")
            fkey = frag.get("fragment_key") or (
                fragment_key(pr_num, mid) if pr_num is not None and mid else None
            )
            if fkey and fkey in already_keys:
                skipped.append({
                    "path": str(fp),
                    "pr_number": pr_num,
                    "mutation_id": mid,
                    "family": fam,
                    "reason": "already_merged",
                })
                continue

            eff_wealth = float(wealth) if wealth is not None else float(frag["wealth"])
            st = pools.setdefault(fam, {"spent": 0.0, "looks": 0})
            sim_spent = float(st["spent"])
            sim_looks = int(st["looks"])
            fits = True
            refuse_info: dict[str, Any] = {}
            fdr_snaps: dict[tuple[str, str], tuple[dict[str, Any], float | None]] = {}

            for ev in frag["events"]:
                kind = ev.get("event")
                if kind == "look_spend":
                    alpha_ev = float(ev["alpha"])
                    rem = eff_wealth - sim_spent
                    if rem < alpha_ev - 1e-12:
                        fits = False
                        refuse_info = {
                            "reason": "family_budget_exhausted",
                            "remaining": round(max(0.0, rem), 6),
                            "needed": round(alpha_ev, 6),
                            "wealth": eff_wealth,
                        }
                        break
                    sim_spent += alpha_ev
                    sim_looks += 1
                elif kind == "look_refund":
                    sim_spent = max(0.0, sim_spent - float(ev["alpha"]))

            if fits:
                fdr_by_algo: dict[str, list[dict[str, Any]]] = {}
                for ev in frag["events"]:
                    if ev.get("event") == "fdr_step":
                        algo = str(ev.get("algorithm", "saffron"))
                        fdr_by_algo.setdefault(algo, []).append(ev)
                for algo, fevs in fdr_by_algo.items():
                    t_alpha = float(fevs[0].get("target_alpha", 0.05))
                    key = (fam, algo)
                    fp_obj, rec_t = _get_fdr_pool(fam, algo, t_alpha)
                    if key not in fdr_snaps:
                        fdr_snaps[key] = (fp_obj.snapshot(), rec_t)
                    ok, info = validate_and_apply_fdr_steps(fp_obj, rec_t, fevs)
                    if not ok:
                        fits = False
                        refuse_info = info
                        break
                    if rec_t is None:
                        fdr_pools[key] = (fp_obj, t_alpha)

            if not fits:
                for key, (snap, old_rec) in fdr_snaps.items():
                    fp_obj, _ = fdr_pools[key]
                    fp_obj.restore(snap)
                    fdr_pools[key] = (fp_obj, old_rec)
                refused.append({
                    "path": str(fp),
                    "pr_number": pr_num,
                    "mutation_id": mid,
                    "family": fam,
                    **refuse_info,
                })
                continue

            verdict_val = ""
            for ev in frag["events"]:
                ev_copy = dict(ev)
                if ev_copy.get("event") == "verdict":
                    verdict_val = str(ev_copy.get("verdict", ""))
                    if isinstance(ev_copy.get("detail"), dict):
                        det = dict(ev_copy["detail"])
                        det.pop("provisional", None)
                        ev_copy["detail"] = det
                    if pr_num is not None:
                        ev_copy["pr_number"] = pr_num
                    if fkey:
                        ev_copy["fragment_key"] = fkey
                _append(ledger_path, ev_copy)

            st["spent"] = sim_spent
            st["looks"] = sim_looks
            if fkey:
                already_keys.add(fkey)
            merged.append({
                "path": str(fp),
                "pr_number": pr_num,
                "mutation_id": mid,
                "family": fam,
                "verdict": verdict_val,
            })

    if delete_merged:
        for item in merged:
            Path(item["path"]).unlink(missing_ok=True)

    return {"merged": merged, "refused": refused, "skipped": skipped}
