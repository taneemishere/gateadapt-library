"""gateadapt CLI: admit / compare / sequence / audit / power / replay / status / init.

Exit codes for `admit`, `compare`, and `sequence`: 0 COMMIT or SCOPE_CORRECT ·
1 REJECT · 3 ABSTAIN_WITH_RECORD (unknown is not passed; `--abstain-ok` maps it
to 0). Every command: 2 bad input (usage, files, scope, cache, ledger) · 4 the
agent's run() or command failed. A crash never exits 1, so it can't read as
REJECT. GATEADAPT_DEBUG=1 shows the full traceback.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .adapters import SUPPORTED_FORMATS, command_run, compare_runs
from .decks import Deck, DeckRole, load_tasks
from .errors import AgentError, InputError
from .gate import Gate
from .guardrails import Guardrails
from .ledger import fragment_key, merge_fragments, write_fragment
from .models import LifecycleState, Mutation, Verdict
from .multimetric import audit_multi_metric_runs
from .replay import format_replay, replay
from .report import format_json, format_junit, format_markdown
from .stats import MIN_NI_MARGIN, min_exact_n, parse_bounds, tasks_needed
from .surface import code_fingerprint

EXIT_PASS, EXIT_REJECT, EXIT_INPUT, EXIT_ABSTAIN, EXIT_AGENT = 0, 1, 2, 3, 4


def _load_mapping(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"{path}: no such file")
    text = p.read_text(encoding="utf-8")
    try:
        if p.suffix in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
    except Exception as e:  # noqa: BLE001, yaml and json raise different types
        mark = getattr(e, "problem_mark", None)
        if mark is not None:
            detail = f"line {mark.line + 1}, column {mark.column + 1}: {e.problem}"
        else:
            detail = " ".join(str(e).split())
        raise InputError(f"{path}: cannot parse ({detail})") from e
    if not isinstance(data, dict):
        raise InputError(f"{path}: expected a mapping at the top level")
    return data


def _load_mutation(path: str) -> Mutation:
    try:
        return Mutation.from_dict(_load_mapping(path))
    except InputError as e:
        msg = str(e)
        raise InputError(msg if msg.startswith(path) else f"{path}: {msg}") from e


def _load_run(spec: str):
    """'path/to/file.py:func' or 'module.path:func'."""
    # rpartition: a Windows path ("C:\\work\\agent.py:run") has a colon of its own
    target, _, attr = spec.rpartition(":")
    # "C:\\agent.py" splits at the drive colon; a path-like tail means the
    # function name is missing, not that the function is called "\\agent.py"
    if not target or not attr or attr.endswith(".py") or any(c in attr for c in "/\\"):
        raise InputError(f"expected 'file.py:function' or 'module:function', got {spec!r}")
    if target.endswith(".py"):
        if not Path(target).is_file():
            raise InputError(f"{target}: no such file")
        mod = importlib.util.spec_from_file_location("gateadapt_user_run", target)
        module = importlib.util.module_from_spec(mod)
        try:
            mod.loader.exec_module(module)  # type: ignore[union-attr]
        except Exception as e:  # noqa: BLE001, the user's module failed to import
            raise AgentError(f"importing {target} raised {type(e).__name__}: {e}") from e
    else:
        try:
            module = importlib.import_module(target)
        except ModuleNotFoundError as e:
            # the target (or its parent package) not existing is bad input;
            # a missing module deeper in the user's own import chain is the
            # agent failing to import, same as a file that raises
            missing = getattr(e, "name", "") or ""
            if target == missing or target.startswith(missing + "."):
                raise InputError(f"cannot import {target!r}: {e}") from e
            raise AgentError(f"importing {target!r} raised {type(e).__name__}: {e}") from e
        except Exception as e:  # noqa: BLE001, the user's module failed to import
            raise AgentError(f"importing {target!r} raised {type(e).__name__}: {e}") from e
    fn = module
    for part in attr.split("."):
        if not hasattr(fn, part):
            raise InputError(f"{target} has no {attr!r}")
        fn = getattr(fn, part)
    if not callable(fn):
        raise InputError(f"{spec} is not callable")
    return fn


def _build_guardrails(args) -> Guardrails | None:
    g = Guardrails(
        max_cost_usd=getattr(args, "max_cost", None),
        max_p95_latency_ms=getattr(args, "max_p95_latency_ms", None),
        max_cost_increase_pct=getattr(args, "max_cost_increase_pct", None),
        max_latency_increase_pct=getattr(args, "max_latency_increase_pct", None),
        zero_tolerance=tuple(getattr(args, "zero_tolerance", None) or ()),
    )
    return g if g.active else None


def _build_gate(args, tasks_role="dev") -> Gate:
    dev = load_tasks(args.tasks)
    probe = load_tasks(args.probe) if getattr(args, "probe", None) else None
    audit = load_tasks(args.audit) if getattr(args, "audit", None) else None
    reserve = load_tasks(args.reserve) if getattr(args, "reserve", None) else None
    generate = _load_run(args.generate) if getattr(args, "generate", None) else None
    cmd_spec = getattr(args, "cmd_runner", None)
    if cmd_spec:
        run = command_run(cmd_spec, check_executable=True)
    else:
        run = _load_run(args.run) if getattr(args, "run", None) else None
    name = getattr(args, "name", None)
    if name is None and run is not None:
        # the cache key carries a hash of the agent's code: the --run file
        # (which a live_run closure's own source can't show) plus --code
        run_spec = getattr(args, "run", None) or ""
        target = run_spec.rpartition(":")[0] if run_spec else ""
        paths = ([target] if target.endswith(".py") else []) + list(getattr(args, "code", None) or [])
        missing = [p for p in paths if not Path(p).exists()]
        if missing:
            raise InputError(f"--code {missing[0]}: no such file or directory")
        base = getattr(run, "__qualname__", "run")
        name = f"{base}#{code_fingerprint(paths)}" if paths else None
    return Gate(
        run=run,
        dev=dev,
        probe=probe,
        audit=audit,
        reserve=reserve,
        generate=generate,
        draws=args.draws,
        alpha=args.alpha,
        wealth=getattr(args, "wealth", None),
        looks=getattr(args, "looks", 4),
        items_per_round=getattr(args, "items_per_round", 24),
        min_n=args.min_n,
        seed=args.seed,
        cache_path=getattr(args, "cache", None),
        ledger_path=getattr(args, "ledger", None),
        ledger_read_only=_is_ledger_read_only(args),
        name=name,
        workers=getattr(args, "workers", 1),
        mode=getattr(args, "mode", "superiority"),
        margin=getattr(args, "margin", None),
        guardrails=_build_guardrails(args),
        trials=getattr(args, "trials", 1),
        pass_k=getattr(args, "pass_k", None),
        multiplicity=getattr(args, "multiplicity", "alpha_pool"),
        strict_panel_disjoint=bool(getattr(args, "strict_panel_disjoint", False)),
        bounds=getattr(args, "bounds", None),
        budget_usd=getattr(args, "budget_usd", None),
        max_call_cost_usd=getattr(args, "max_call_cost_usd", None),
        max_generate_cost_usd=getattr(args, "max_generate_cost_usd", None),
    )


def _is_ledger_read_only(args) -> bool:
    return bool(
        getattr(args, "ledger_read_only", False)
        or getattr(args, "write_fragment", None)
        or getattr(args, "fragment_dir", None)
    )


def _maybe_write_fragment(args, fragment: dict[str, Any] | None) -> Path | None:
    wf = getattr(args, "write_fragment", None)
    fdir = getattr(args, "fragment_dir", None)
    if not wf and not fdir:
        return None
    if fragment is None:
        return None
    frag = dict(fragment)
    pr_raw = getattr(args, "pr_number", None) or os.environ.get("GITHUB_PR_NUMBER")
    if pr_raw is None or not str(pr_raw).strip():
        raise InputError(
            "--pr-number (or $GITHUB_PR_NUMBER) is required when writing a PR ledger fragment"
        )
    from .ledger import _validate_pr_number

    pr_num = _validate_pr_number(pr_raw)
    frag["pr_number"] = pr_num
    frag["fragment_key"] = fragment_key(pr_num, str(frag.get("mutation_id", "")))
    if fdir:
        return write_fragment(fdir, frag, is_dir=True)
    return write_fragment(wf, frag, is_dir=False)


def _print_verdict(d) -> None:
    det = d.detail
    prov = " (PROVISIONAL — read-only ledger; replayed on merge)" if det.get("provisional") else ""
    print(f"verdict: {d.verdict.value}{prov}")
    mult = det.get("multiplicity")
    if mult in ("saffron", "e_lond"):
        fdr_info = det.get("fdr") or {}
        alg = "e-LOND" if mult == "e_lond" else "SAFFRON"
        alpha_t = det.get("alpha", fdr_info.get("alpha_t"))
        target = det.get("fdr_target", fdr_info.get("target_alpha"))
        fdr_hat = det.get("fdr_hat", fdr_info.get("fdr_hat"))
        step = det.get("fdr_step_index", fdr_info.get("step"))
        fparts = [alg]
        if step is not None:
            fparts.append(f"step #{step}")
        if isinstance(alpha_t, int | float):
            fparts.append(f"α_t {alpha_t:.4f}")
        if mult == "e_lond" and "e" in det:
            ev = det["e"]
            eth = det.get("e_threshold")
            ev_s = "inf" if ev == "inf" else f"{float(ev):.3f}"
            eth_s = "inf" if eth == "inf" else (f"{float(eth):.2f}" if isinstance(eth, int | float) else "?")
            fparts.append(f"E {ev_s} (threshold {eth_s})")
        if isinstance(target, int | float):
            fparts.append(f"target FDR {target:g}")
        if isinstance(fdr_hat, int | float):
            fparts.append(f"fdr_hat {fdr_hat:.4f}")
        print("  multiplicity: " + " · ".join(fparts))
    ov = det.get("panel_overlap")
    if isinstance(ov, dict):
        arts = ", ".join(ov.get("overlapping_artifacts", ())[:5])
        print(
            f"  WARNING (shared panel overlap under SAFFRON): "
            f"{ov.get('max_overlap_tasks', 0)} shared tasks "
            f"({ov.get('max_overlap_ratio', 0.0) * 100:.1f}%) across "
            f"{ov.get('overlapping_entries', 0)} prior family entries ({arts}); "
            "consider --multiplicity e-lond or disjoint panels"
        )
    if det.get("mode") == "multi_metric" and "status" in det and "metrics" in det:
        rev_m = det.get("revoked_metrics") or []
        rev_s = f" · revoked: {', '.join(rev_m)}" if rev_m else ""
        print(
            f"  multi-metric audit ({det.get('metric_policy', 'iut')}) · "
            f"status: {det['status']} · n={det.get('n', 0)} · harm α={det.get('harm_alpha', 0.0):.4f}{rev_s}"
        )
        for m in det["metrics"]:
            if not isinstance(m, dict):
                continue
            st = "HARM" if m.get("harm") else "OK"
            mode_s = f"NI -{m['margin']:g}" if m.get("mode") == "non_inferior" else "superiority"
            p_val = m.get("p_inferiority", m.get("p", 1.0))
            print(
                f"    [{st}] {m['name']} ({mode_s}): diff {m.get('diff', 0.0):+.3f}, "
                f"p {p_val:.4f}, wins {m.get('wins', 0)} losses {m.get('losses', 0)}"
            )
    elif det.get("mode") == "multi_metric" and "metrics" in det:
        dev_n = det.get("dev_n", det.get("region_n", 0))
        if mult == "e_lond" and "e" in det:
            ev_s = "inf" if det["e"] == "inf" else f"{float(det['e']):.3f}"
            eth = det.get("e_threshold")
            eth_s = "inf" if eth == "inf" else (f"{float(eth):.2f}" if isinstance(eth, int | float) else "?")
            print(
                f"  multi-metric ({det.get('metric_policy', 'iut')}, e-LOND) · "
                f"region: {det['region_n']}/{dev_n} items · "
                f"composite E {ev_s} vs {eth_s} @ α_t {det['alpha']:.4f}"
            )
        else:
            print(
                f"  multi-metric ({det.get('metric_policy', 'iut')}) · "
                f"region: {det['region_n']}/{dev_n} items · "
                f"composite p {det['p']:.4f} @ α {det['alpha']:.4f}"
            )
        for m in det["metrics"]:
            status = "REJECT" if m.get("rejected") else ("PASS" if m.get("passed") else "BLOCK")
            mode_s = (
                f"NI -{m['margin']:g}" if m["mode"] == "non_inferior" else "superiority"
            )
            if mult == "e_lond" and "e" in m:
                ev_s = "inf" if m["e"] == "inf" else f"{float(m['e']):.3f}"
                eth = m.get("e_threshold")
                eth_s = "inf" if eth == "inf" else (f"{float(eth):.2f}" if isinstance(eth, int | float) else "?")
                p_part = f"E {ev_s} (thresh {eth_s}, p {m['p']:.4f})"
            elif "p_adjusted" in m:
                p_part = f"p {m['p']:.4f} (Holm {m['p_adjusted']:.4f} < {m['alpha_threshold']:.4f})"
            elif m["mode"] == "non_inferior":
                p_part = f"1-sided p_NI {m['p']:.4f} (vs α/2 {m['alpha_threshold']:.4f})"
            else:
                p_part = f"p {m['p']:.4f} (α {m['alpha_threshold']:.4f})"
            if "ci" in m:
                lo, hi = m["ci"]
                ci_part = f"CI [{lo:+.3f}, {hi:+.3f}]"
            elif "ci_fragment" in m:
                lo, hi = m["ci_fragment"]
                ci_part = f"fragment CI [{lo:+.3f}, {hi:+.3f}] (stale)"
            else:
                ci_part = "CI n/a"
            print(
                f"    [{status}] {m['name']} ({mode_s}): "
                f"diff {m['diff']:+.3f}, {p_part}, {ci_part}, "
                f"wins {m['wins']} losses {m['losses']}"
            )
            ni_f = m.get("ni_feasibility")
            if isinstance(ni_f, dict) and not ni_f.get("zero_diff_feasible", True):
                min_m = ni_f.get("min_margin_at_n")
                min_n = ni_f.get("min_n_for_margin")
                n_msg = f" or n >= {min_n}" if min_n is not None else ""
                m_msg = f"margin > {min_m:.4f}" if isinstance(min_m, int | float) and min_m < 1.0 else "no margin < 1"
                print(f"      infeasible NI margin -{ni_f['margin']:g} at n={ni_f['n']}: need {m_msg}{n_msg}")
    elif "region_n" in det:
        # a synthesis verdict rests on the fresh test pool, not the dev deck,
        # so "n/dev_n" would read as a share of dev items it isn't
        where = (
            f"fresh test pool: {det['region_n']} items"
            if det.get("decided_by") == "synthesis_pool"
            else f"region: {det['region_n']}/{det['dev_n']} items"
        )
        p_note = (
            f"1-sided p_NI {det['p']:.4f} vs α/2 {det['alpha'] / 2:.4f}"
            if det.get("mode") == "non_inferior" and "alpha" in det and mult != "e_lond"
            else f"p {det['p']:.4f}"
        )
        print(
            f"  {where} · "
            f"paired diff {det['diff']:+.3f} (se {det['diff_se']:.3f}, {p_note}) · "
            f"wins {det['wins']} losses {det['losses']}"
        )
        if "ci" in det:
            lo, hi = det["ci"]
            margin_note = (
                f" (non-inferiority margin -{det['margin']:g})"
                if det.get("mode") == "non_inferior"
                else ""
            )
            print(f"  {det['ci_level'] * 100:g}% CI: [{lo:+.3f}, {hi:+.3f}]{margin_note}")
    if "heterogeneity" in det:
        h = det["heterogeneity"]
        print(
            f"  dev scan: in {h['diff_in']:+.3f} (n {h['n_in']}) · "
            f"out {h['diff_out']:+.3f} (n {h['n_out']})"
        )
        print(f"  narrowed scope: {det['narrowed_scope']}")
    if "synthesis_rounds" in det:
        for r in det["synthesis_rounds"]:
            if "reason" in r:
                print(f"  synthesis round {r['k']}: {r['reason']}")
            else:
                print(
                    f"  synthesis round {r['k']}: drew {r['items_drawn']} fresh · "
                    f"test pool {r['test_n']} · diff {r['diff']:+.3f} (p {r['p']:.4f} @ α {r['alpha']:.3f}) · {r['verdict']}"
                )
    n = det.get("needed") or {}
    if n.get("need") or n.get("min_items"):
        parts = []
        if n.get("min_items"):
            parts.append(f"at least {n['min_items']} more items (min_n)")
        if n.get("need"):
            plural = "" if n["need"] == 1 else "s"
            what = (
                f"decisive pair{plural}, best case"
                if n.get("unit") == "decisive_pairs"
                else f"item{plural}"
            )
            parts.append(f"~{n['need']} more {what} at ±{n['at_effect']:.2f}")
        print(f"  underpowered: have {n['have']} in-scope · need " + " · ".join(parts))
    ni_feas = det.get("ni_feasibility")
    if isinstance(ni_feas, dict) and not ni_feas.get("zero_diff_feasible", True):
        method = ni_feas.get("method", "non_inferior")
        min_m = ni_feas.get("min_margin_at_n")
        min_n = ni_feas.get("min_n_for_margin")
        margin_v = ni_feas.get("margin")
        n_v = ni_feas.get("n")
        if isinstance(min_m, int | float) and min_m < 1.0:
            at_n_msg = f"need margin > {min_m:.4f} at n={n_v}"
        else:
            at_n_msg = f"no margin < 1.0 is certifiable at n={n_v}"
        n_msg = f", or n >= {min_n} for margin {margin_v:g}" if min_n is not None else ""
        print(
            f"  infeasible margin: {method} cannot certify margin {margin_v:g} at n={n_v} "
            f"(alpha={ni_feas.get('alpha', 0.05):g}) even at zero diff; {at_n_msg}{n_msg}"
        )
    if det.get("reason") == "family_budget_exhausted":
        print(
            f"  reason: family {det.get('family', '?')!r} has spent its alpha budget on "
            "unresolved looks, so nothing was measured. Raise --wealth or start a new family"
        )
    if "g0_violations" in det:
        for v in det["g0_violations"]:
            print(f"  g0: {v}")
    if "caught_by" in det:
        pr = det.get("probe")
        why = f" ({pr['reason']}: probe diff {pr['diff']:+.3f} on {pr['n']} items)" if pr and pr.get("reason") else ""
        print(f"  caught by: {det['caught_by']}{why}")
    if "guardrails" in det:
        gr = det["guardrails"]
        gm = gr.get("metrics") or {}
        gparts = []
        if "cost_usd" in gm:
            c = gm["cost_usd"]
            pct = f" ({c['pct_change']:+.1f}%)" if "pct_change" in c else ""
            vs = f" vs ${c['base_mean']:.4f}" if "base_mean" in c else ""
            gparts.append(f"cost ${c['cand_mean']:.4f}{vs}{pct}")
        if "p95_latency_ms" in gm:
            la = gm["p95_latency_ms"]
            pct = f" ({la['pct_change']:+.1f}%)" if "pct_change" in la else ""
            vs = f" vs {la['base_p95']:.1f}ms" if "base_p95" in la else ""
            gparts.append(f"p95 latency {la['cand_p95']:.1f}ms{vs}{pct}")
        if gparts:
            print("  guardrails: " + " · ".join(gparts))
        for b in gr.get("breaches") or []:
            print(f"  guardrail breach ({b['rule']}): {b['message']}")
    if "trials" in det:
        tr = det["trials"]
        t_range = (
            f"{tr['min_trials']}"
            if tr["min_trials"] == tr["max_trials"]
            else f"{tr['min_trials']}-{tr['max_trials']}"
        )
        tparts = [f"{t_range} trials/task ({tr['total_trials']} total, task-clustered)"]
        if "pass_at_k" in tr:
            pk = tr["pass_at_k"]
            tparts.append(f"pass@{pk['k']} {pk['cand']:.3f} vs {pk['base']:.3f}")
        if "pass_power_k" in tr:
            pp = tr["pass_power_k"]
            tparts.append(f"pass^{pp['k']} {pp['cand']:.3f} vs {pp['base']:.3f}")
        if tr.get("pass_k_skipped_reason"):
            tparts.append(f"note: {tr['pass_k_skipped_reason']}")
        print("  trials: " + " · ".join(tparts))
    if "transfer_probe" in det:
        print(f"  transfer probe: {det['transfer_probe']}")
    if "pairing" in det:
        pr = det["pairing"]
        print(
            f"  pairing: {pr['paired']} shared · "
            f"dropped {pr['only_base']} baseline-only, {pr['only_cand']} candidate-only"
        )
    for ev in det.get("lifecycle", []):
        if ev["event"] == "promote":
            print(
                f"  lifecycle: promoted deferred {ev['artifact_id']} "
                f"(conditional gain +{ev['gain']:.3f} with {ev['partner']})"
            )
        elif ev["event"] == "interaction":
            print(f"  lifecycle: interaction detected {ev['pair']} (gain {ev['gain']:+.3f})")
        elif ev["event"] == "revoke":
            print(f"  lifecycle: revoked {ev['artifact_id']} ({ev['reason']})")


@contextmanager
def _isolate_machine_stdout(enabled: bool):
    """When --json or --markdown is requested, redirect sys.stdout to
    sys.stderr once before any agent or worker threads run, returning the
    real stdout stream exclusively for the final machine report."""
    real_out = sys.stdout
    if enabled:
        sys.stdout = sys.stderr
    try:
        yield real_out
    finally:
        if enabled:
            sys.stdout = real_out


def _write_report_files(
    args,
    decisions,
    *,
    suite_name: str,
    title: str,
    extra_lines: list[str] | None = None,
    json_extra: dict[str, Any] | None = None,
    junit_decisions=None,
) -> None:
    if getattr(args, "json_out", None):
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(format_json(decisions, extra=json_extra) + "\n", encoding="utf-8")
    if getattr(args, "junit", None):
        p = Path(args.junit)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            format_junit(decisions if junit_decisions is None else junit_decisions, suite_name=suite_name),
            encoding="utf-8",
        )
    if getattr(args, "summary_file", None):
        p = Path(args.summary_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            format_markdown(decisions, title=title, extra_lines=extra_lines),
            encoding="utf-8",
        )


def _emit_single(args, d, *, suite_name: str, title: str, out=None) -> None:
    stream = sys.stdout if out is None else out
    if args.json:
        print(format_json(d), file=stream)
    elif args.markdown:
        print(format_markdown(d, title=title), end="", file=stream)
    else:
        _print_verdict(d)
    _write_report_files(args, d, suite_name=suite_name, title=title)


def cmd_admit(args) -> int:
    fail_on = _resolve_fail_on(args)
    with _isolate_machine_stdout(bool(args.json or args.markdown)) as out:
        cfg = _load_mapping(args.config)
        mut = _load_mutation(args.mutation)
        gate = _build_gate(args)
        d = gate.admit(cfg, mut)
        _maybe_write_fragment(args, gate.last_fragment)
        _emit_single(
            args, d, suite_name="gateadapt.admit", title=f"GateAdapt: {d.artifact_id}", out=out
        )
    return _exit_code([d.verdict], fail_on=fail_on)


def cmd_compare(args) -> int:
    fail_on = _resolve_fail_on(args)
    with _isolate_machine_stdout(bool(args.json or args.markdown)) as out:
        frag_box: dict[str, Any] = {}
        d = compare_runs(
            args.baseline,
            args.candidate,
            fmt=args.format,
            scorer=args.scorer,
            tasks=args.tasks,
            scope=args.scope,
            probe_base=args.probe_base,
            probe_cand=args.probe_cand,
            reserve_base=args.reserve_base,
            reserve_cand=args.reserve_cand,
            artifact_id=args.id,
            kind=args.kind,
            family=args.family,
            mode=args.mode,
            margin=args.margin,
            guardrails=_build_guardrails(args),
            alpha=args.alpha,
            wealth=args.wealth,
            looks=args.looks,
            items_per_round=args.items_per_round,
            min_n=args.min_n,
            seed=args.seed,
            ledger_path=args.ledger,
            ledger_read_only=_is_ledger_read_only(args),
            fragment_out=frag_box,
            pass_k=getattr(args, "pass_k", None),
            intersect=args.intersect,
            multiplicity=getattr(args, "multiplicity", "alpha_pool"),
            metrics=getattr(args, "metric", None),
            metric_policy=getattr(args, "metric_policy", None),
            bounds=getattr(args, "bounds", None),
            strict_panel_disjoint=bool(getattr(args, "strict_panel_disjoint", False)),
            junit_trials=bool(getattr(args, "junit_trials", False)),
            junit_time_as_latency=bool(getattr(args, "junit_time_as_latency", False)),
        )
        _maybe_write_fragment(args, frag_box or None)
        _emit_single(
            args, d, suite_name="gateadapt.compare", title=f"GateAdapt: {d.artifact_id}", out=out
        )
    return _exit_code([d.verdict], fail_on=fail_on)


def _resolve_fail_on(args) -> str:
    fail_on = getattr(args, "fail_on", None)
    abstain_ok = bool(getattr(args, "abstain_ok", False))
    if fail_on is not None and abstain_ok:
        raise InputError("cannot combine --fail-on with --abstain-ok")
    if fail_on is not None:
        return str(fail_on)
    return "reject" if abstain_ok else "abstain"


def _exit_code(verdicts: list[Verdict], abstain_ok: bool = False, *, fail_on: str | None = None) -> int:
    """Resolve CLI exit code from verdicts and exit policy.

    - fail_on='abstain' (default): REJECT -> 1, ABSTAIN -> 3, COMMIT -> 0
    - fail_on='reject' (or abstain_ok=True): REJECT -> 1, ABSTAIN -> 0, COMMIT -> 0
    - fail_on='never': REJECT -> 0, ABSTAIN -> 0, COMMIT -> 0 (shadow/warn-only)
    """
    policy = fail_on if fail_on is not None else ("reject" if abstain_ok else "abstain")
    if policy == "never":
        return EXIT_PASS
    if Verdict.REJECT in verdicts:
        return EXIT_REJECT
    if Verdict.ABSTAIN_WITH_RECORD in verdicts and policy == "abstain":
        return EXIT_ABSTAIN
    return EXIT_PASS


def _require_ledger(path: str | None) -> None:
    # audit and status only read the record: a mistyped path must not pass
    # for an empty ledger (admit, which writes, may start a new one)
    if not path or not Path(path).is_file():
        raise InputError(f"--ledger {path}: no such file")


def cmd_audit(args) -> int:
    _require_ledger(args.ledger)
    with _isolate_machine_stdout(bool(args.json or args.markdown)) as out:
        cfg = _load_mapping(args.config)
        gate = _build_gate(args)
        committed = gate.committed
        artifact_ids = getattr(args, "artifact", None) or None
        if not committed and not artifact_ids:
            if args.json:
                print(format_json([], extra={"audit_report": {}}), file=out)
            elif args.markdown:
                print(format_markdown([], title="GateAdapt Audit"), end="", file=out)
            else:
                print("nothing committed in the ledger")
            _write_report_files(
                args,
                [],
                suite_name="gateadapt.audit",
                title="GateAdapt Audit",
                json_extra={"audit_report": {}},
            )
            return 0
        decisions = gate.audit(cfg, artifact_ids=artifact_ids)
        exit_code = 1 if any(d.detail.get("status") == "revoked" for d in decisions) else 0
        rep = gate.audit_report(cfg)
        extra_lines: list[str] = []
        if rep.get("n"):
            extra_lines.append(
                f"_Audit-deck read: diff `{rep['diff']:+.3f}` on {rep['n']} items (p={rep['p']:.4f})_"
            )
        if args.json:
            print(format_json(decisions, extra={"audit_report": rep}), file=out)
        elif args.markdown:
            print(
                format_markdown(decisions, title="GateAdapt Audit", extra_lines=extra_lines),
                end="",
                file=out,
            )
        else:
            print(f"re-auditing {len(decisions)} committed mutation(s)")
            for d in decisions:
                status = d.detail.get("status", "")
                print(
                    f"  {d.artifact_id}: {status} · diff {d.detail.get('diff', 0.0):+.3f} "
                    f"(n {d.detail.get('n', 0)})"
                )
            if rep.get("n"):
                print(f"  audit-deck read: diff {rep['diff']:+.3f} on {rep['n']} items (p {rep['p']:.4f})")
        _write_report_files(
            args,
            decisions,
            suite_name="gateadapt.audit",
            title="GateAdapt Audit",
            extra_lines=extra_lines,
            json_extra={"audit_report": rep},
        )
    return exit_code


def cmd_audit_multi(args) -> int:
    _require_ledger(args.ledger)
    with _isolate_machine_stdout(bool(args.json or args.markdown)) as out:
        d = audit_multi_metric_runs(
            args.ledger,
            args.artifact_id,
            args.baseline,
            args.candidate,
            fmt=args.format,
            tasks=getattr(args, "tasks", None),
            intersect=args.intersect,
            alpha=args.alpha,
            min_n=args.min_n,
            pass_k=getattr(args, "pass_k", None),
            ledger_read_only=bool(getattr(args, "ledger_read_only", False)),
        )
        _emit_single(
            args,
            d,
            suite_name="gateadapt.audit_multi",
            title=f"GateAdapt Multi-Metric Audit: {d.artifact_id}",
            out=out,
        )
    return EXIT_REJECT if d.detail.get("status") == "revoked" else EXIT_PASS


def cmd_power(args) -> int:
    bounds = parse_bounds(args.bounds) if getattr(args, "bounds", None) else None
    span = (bounds[1] - bounds[0]) if bounds is not None else 1.0
    scaled_effect = abs(args.effect) / span
    if not (math.isfinite(args.effect) and MIN_NI_MARGIN <= scaled_effect <= 1.0):
        raise InputError(
            f"--effect must be finite with magnitude in [{MIN_NI_MARGIN * span:g}, {span:g}], got {args.effect!r}"
        )
    if not (math.isfinite(args.base) and 0.0 <= args.base <= 1.0):
        raise InputError(f"--base must be in [0, 1], got {args.base!r}")
    if not (math.isfinite(args.alpha) and 0.0 < args.alpha < 1.0):
        raise InputError(f"--alpha must be in (0, 1), got {args.alpha!r}")
    if not (math.isfinite(args.power) and 0.0 < args.power < 1.0):
        raise InputError(f"--power must be in (0, 1), got {args.power!r}")
    min_n = getattr(args, "min_n", 8)
    if isinstance(min_n, bool) or not isinstance(min_n, int) or min_n < 1:
        raise InputError(f"--min-n must be an integer >= 1, got {min_n!r}")
    rho = getattr(args, "rho", 0.0)
    if not (math.isfinite(rho) and -1.0 <= rho <= 1.0):
        raise InputError(f"--rho must be in [-1, 1], got {rho!r}")
    pilot_base = getattr(args, "baseline", None)
    pilot_cand = getattr(args, "candidate", None)
    if bool(pilot_base) != bool(pilot_cand):
        raise InputError("--baseline and --candidate must be supplied together for pilot power estimation")
    floor_n = max(min_exact_n(args.alpha), min_n)
    if pilot_base and pilot_cand:
        from statistics import NormalDist, stdev

        from .adapters import load_eval_run

        fmt = getattr(args, "format", "auto")
        scorer = getattr(args, "scorer", None)
        b_map = load_eval_run(pilot_base, fmt=fmt, scorer=scorer, bounds=bounds)
        c_map = load_eval_run(pilot_cand, fmt=fmt, scorer=scorer, bounds=bounds)
        shared = sorted(set(b_map) & set(c_map))
        if len(shared) < 2:
            raise InputError(
                f"pilot power estimation needs at least 2 shared tasks, found {len(shared)}"
            )
        b_scores = [b_map[tid].score for tid in shared]
        c_scores = [c_map[tid].score for tid in shared]
        is_binary = all(s in (0.0, 1.0) for s in b_scores) and all(
            s in (0.0, 1.0) for s in c_scores
        )
        if args.stat == "sign":
            if not is_binary:
                raise InputError(
                    "--stat sign requires binary {0, 1} pilot scores; use --stat z for continuous pilots"
                )
            discordant = sum(1 for b, c in zip(b_scores, c_scores, strict=True) if b != c)
            p_disc = discordant / len(shared)
            if p_disc <= 0.0:
                raise InputError(
                    "pilot has zero discordant binary pairs for --stat sign; supply a larger pilot or use --base/--rho"
                )
            za = NormalDist().inv_cdf(1 - args.alpha / 2)
            zb = NormalDist().inv_cdf(args.power)
            raw_need = ((za + zb) ** 2 * max(p_disc, scaled_effect)) / (scaled_effect * scaled_effect)
            need = max(floor_n, math.ceil(raw_need))
            print(
                f"paired tasks needed: {need} "
                f"(effect ±{abs(args.effect):g}, pilot discordant rate {p_disc:.4f} on {len(shared)} paired binary tasks, "
                f"α {args.alpha}, power {args.power}, sign-test, floor {floor_n})"
            )
        else:
            diffs = [c - b for b, c in zip(b_scores, c_scores, strict=True)]
            diff_sd = stdev(diffs)
            if diff_sd <= 0.0:
                raise InputError(
                    "pilot paired diffs have zero variance; supply a larger pilot or use --rho"
                )
            need = tasks_needed(
                effect=scaled_effect,
                alpha=args.alpha,
                power=args.power,
                diff_sd=diff_sd,
                min_n=min_n,
            )
            if need <= 0:
                raise InputError(
                    f"cannot estimate paired tasks needed for effect={args.effect!r}, diff_sd={diff_sd * span:.4f}"
                )
            print(
                f"paired tasks needed: {need} "
                f"(effect ±{abs(args.effect):g}, pilot diff_sd {diff_sd * span:.4f} on {len(shared)} paired tasks, "
                f"α {args.alpha}, power {args.power}, z-test, floor {floor_n})"
            )
    else:
        need = tasks_needed(
            effect=scaled_effect,
            base=args.base,
            alpha=args.alpha,
            power=args.power,
            stat=args.stat,
            rho=rho,
            min_n=min_n,
        )
        if need <= 0:
            raise InputError(
                f"cannot estimate paired tasks needed for effect={args.effect!r}, base={args.base!r}, rho={rho!r}"
            )
        rho_note = f", ρ {rho}" if rho != 0.0 else ""
        print(
            f"paired tasks needed: {need} "
            f"(effect ±{abs(args.effect):g}, base {args.base}{rho_note}, α {args.alpha}, "
            f"power {args.power}, {args.stat}-test, floor {floor_n})"
        )
    if args.tasks:
        tasks = load_tasks(args.tasks)
        if args.scope:
            from .models import Mutation

            m = Mutation(id="__probe__", patch={"x": 1}, scope=args.scope)
            region = [t for t in tasks if m.fires(t)]
        else:
            region = tasks
        have = len(region)
        print(f"  in scope: {have} → need ~{max(need - have, 0)} more" if have < need else f"  in scope: {have} → sufficient")
    return 0


def cmd_sequence(args) -> int:
    """Admit a stream of mutations through ONE persistent gate, the
    lifecycle story: deferred artifacts wait, promotions and revocations
    happen as later commits change the committed set."""
    fail_on = _resolve_fail_on(args)
    with _isolate_machine_stdout(bool(args.json or args.markdown)) as out:
        cfg = _load_mapping(args.config)
        gate = _build_gate(args)
        ids: list[str] = []
        decisions = []
        # order is the experiment: a deferred artifact can only promote when its
        # partner arrives later, so the paths run exactly as given
        if getattr(args, "write_fragment", None) and len(args.mutations) > 1:
            raise InputError(
                "--write-fragment supports a single mutation; use --fragment-dir with sequence"
            )
        loaded_muts = [_load_mutation(path) for path in args.mutations]
        gate.preflight_families(loaded_muts)
        for mut in loaded_muts:
            d = gate.admit(cfg, mut)
            _maybe_write_fragment(args, gate.last_fragment)
            decisions.append(d)
            ids.append(mut.id)
            if not args.json and not args.markdown:
                print(f"{mut.id}:")
                _print_verdict(d)
        deferred_list = [{"id": m.id, "retries": r} for m, r in gate.deferred]
        extra_lines: list[str] = []
        if gate.deferred:
            extra_lines.append(
                "Deferred: " + ", ".join(f"`{m.id}` (retries {r})" for m, r in gate.deferred)
            )
        if args.json:
            print(format_json(decisions, extra={"deferred": deferred_list}), file=out)
        elif args.markdown:
            print(
                format_markdown(decisions, title="GateAdapt Sequence", extra_lines=extra_lines),
                end="",
                file=out,
            )
        elif gate.deferred:
            print("deferred:", ", ".join(f"{m.id} (retries {r})" for m, r in gate.deferred))
        # the exit code and JUnit report reflect each artifact's final lifecycle
        # state (e.g., a conditionally promoted artifact passed; a later-revoked
        # artifact failed), while JSON/Markdown keep chronological decisions
        final_map = {
            LifecycleState.COMMITTED: Verdict.COMMIT,
            LifecycleState.CONDITIONAL: Verdict.COMMIT,
            LifecycleState.REJECTED: Verdict.REJECT,
            LifecycleState.REVOKED: Verdict.REJECT,
        }
        from .models import Decision as _Decision

        junit_decisions = []
        verdicts = []
        for d in decisions:
            st_info = gate.artifact_state(d.artifact_id)
            st = st_info["state"]
            fv = final_map.get(st, Verdict.ABSTAIN_WITH_RECORD)
            verdicts.append(fv)
            jdet = dict(d.detail)
            jdet["final_state"] = st.value
            if st == LifecycleState.REVOKED:
                jdet["status"] = "revoked"
                jdet["reason"] = jdet.get("reason") or "revoked"
            junit_decisions.append(_Decision(artifact_id=d.artifact_id, verdict=fv, detail=jdet))

        _write_report_files(
            args,
            decisions,
            suite_name="gateadapt.sequence",
            title="GateAdapt Sequence",
            extra_lines=extra_lines,
            json_extra={"deferred": deferred_list},
            junit_decisions=junit_decisions,
        )
    return _exit_code(verdicts, fail_on=fail_on)


def cmd_replay(args) -> int:
    models = ("9b", "27b") if args.model == "both" else (args.model,)
    if args.autoharness and not (Path(args.autoharness) / "results").is_dir():
        raise InputError(f"--autoharness {args.autoharness}: not an AutoHarness clone (no results/)")
    for m in models:
        print(format_replay(replay(m, root=args.autoharness, min_n=args.min_n)))
        print()
    return 0


def cmd_status(args) -> int:
    """Rebuild lifecycle state from the ledger and report it per artifact."""
    _require_ledger(args.ledger)
    gate = Gate(
        run=lambda t, c: 0.0,
        dev=Deck(role=DeckRole.DEV, items=[]),
        ledger_path=args.ledger,
    )
    states = gate.artifact_states()
    if args.json:
        print(json.dumps(states, sort_keys=True))
        return 0
    if not states:
        print("ledger has no artifacts")
        return 0
    width = max(len(a) for a in states)
    for aid, st in sorted(states.items()):
        extra = {k: v for k, v in st.items() if k != "state"}
        tail = "  " + " ".join(f"{k}={v}" for k, v in extra.items()) if extra else ""
        print(f"{aid:<{width}}  {st['state'].value}{tail}")
    return 0


def cmd_init(args) -> int:
    """Copy the bundled examples into `<dir>/examples`, so the README
    quickstart runs after a plain `pip install gateadapt`."""
    from importlib.resources import files

    try:
        src = files("gateadapt._examples")
    except ModuleNotFoundError:
        # a source checkout: the wheel maps examples/ in at build time, here
        # it is still the repo folder next to src/
        src = Path(__file__).resolve().parents[2] / "examples"
    dest = Path(args.dir) / "examples"
    entries: list[tuple[Any, Path]] = []

    def walk(node, out: Path) -> None:
        for child in node.iterdir():
            if child.name.startswith(("_", ".")):
                continue  # __init__ / __pycache__ / dotfiles
            if child.is_dir():
                walk(child, out / child.name)
            else:
                entries.append((child, out / child.name))

    walk(src, dest)
    clash = [d for _, d in entries if d.exists()]
    if clash and not args.force:
        print(
            f"{len(clash)} file(s) already exist under {dest}, e.g. {clash[0]}; "
            "pass --force to overwrite",
            file=sys.stderr,
        )
        return 2
    for child, target in entries:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(child.read_bytes())
    print(f"wrote {len(entries)} example files to {dest}")
    print("try: gateadapt admit examples/mutations/refusal_contract.yaml \\")
    print("       --config examples/config.yaml --tasks examples/tasks_dev.jsonl \\")
    print("       --probe examples/tasks_probe.jsonl --run examples/toy_agent.py:run")
    return 0


def _safe_stdio() -> None:
    """Verdict lines use non-ASCII (·, α, ±, →). A cp1252 console or pipe,
    the Windows default, can't encode them and would crash the CLI after
    the measurement ran; degrade those characters instead."""
    for stream in (sys.stdout, sys.stderr):
        enc = getattr(stream, "encoding", None) or "ascii"
        try:
            "·α±→".encode(enc)
        except (UnicodeEncodeError, LookupError):
            reconfigure = getattr(stream, "reconfigure", None)
            if reconfigure is not None:
                reconfigure(errors="replace")


def _add_policy_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--mode",
        choices=["superiority", "non-inferior", "non_inferior"],
        default="superiority",
        help="decision mode: superiority (default) or non-inferior",
    )
    p.add_argument(
        "--margin",
        type=float,
        default=None,
        help=f"non-inferiority margin in [{MIN_NI_MARGIN:g}, 1) (default 0.02)",
    )
    p.add_argument("--max-cost", type=float, metavar="USD", help="ceiling on candidate mean cost per task")
    p.add_argument(
        "--max-cost-increase-pct",
        type=float,
        metavar="PCT",
        help="max allowed percent increase in mean cost vs baseline",
    )
    p.add_argument(
        "--max-p95-latency-ms",
        "--max-p95-ms",
        dest="max_p95_latency_ms",
        type=float,
        metavar="MS",
        help="ceiling on candidate p95 latency in milliseconds (alias: --max-p95-ms)",
    )
    p.add_argument(
        "--max-latency-increase-pct",
        type=float,
        metavar="PCT",
        help="max allowed percent increase in p95 latency vs baseline",
    )
    p.add_argument(
        "--zero-tolerance",
        action="append",
        metavar="RULE",
        help="violation label that always rejects (repeatable; '*' rejects any violation)",
    )
    p.add_argument(
        "--multiplicity",
        choices=("alpha-pool", "alpha_pool", "saffron", "e-lond", "e_lond"),
        default="alpha-pool",
        help="multiplicity policy: alpha-pool (default), saffron (online FDR), or e-lond (arbitrary-dependence e-value FDR)",
    )
    p.add_argument(
        "--bounds",
        metavar="LO:HI",
        default=None,
        help="declared score bounds LO:HI for non-[0, 1] scales (e.g. 1:5 or 0:100); out-of-range scores exit 2",
    )
    p.add_argument(
        "--strict-panel-disjoint",
        action="store_true",
        help="exit 2 if a SAFFRON run reuses any task ID already recorded in the same family",
    )


def _add_report_flags(p: argparse.ArgumentParser) -> None:
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="machine-readable JSON verdict")
    fmt.add_argument("--markdown", action="store_true", help="Markdown report for PR comments/summaries")
    p.add_argument("--json-out", metavar="PATH", help="write JSON verdict to PATH (overwrites)")
    p.add_argument("--junit", metavar="PATH", help="write JUnit XML report to PATH (overwrites)")
    p.add_argument("--summary-file", metavar="PATH", help="write Markdown summary to PATH (overwrites)")


def _add_pr_ledger_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--ledger-read-only",
        action="store_true",
        help="read --ledger without writing and mark verdict provisional (for PR jobs)",
    )
    frag_g = p.add_mutually_exclusive_group()
    frag_g.add_argument(
        "--write-fragment",
        metavar="PATH",
        help="write PR ledger fragment JSON to PATH (implies --ledger-read-only)",
    )
    frag_g.add_argument(
        "--fragment-dir",
        metavar="DIR",
        help="write PR ledger fragment into DIR named by PR number + mutation ID (implies --ledger-read-only)",
    )
    p.add_argument(
        "--pr-number",
        metavar="N",
        help="PR number used to key the fragment (defaults to $GITHUB_PR_NUMBER)",
    )


def cmd_ledger_merge(args) -> int:
    res = merge_fragments(
        args.ledger,
        args.fragments,
        wealth=args.wealth,
        delete_merged=args.delete_merged,
        strict_panel_disjoint=bool(getattr(args, "strict_panel_disjoint", False)),
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for item in res["merged"]:
            pr_s = f"PR #{item['pr_number']} " if item.get("pr_number") is not None else ""
            print(f"merged: {pr_s}{item['mutation_id']} ({item['verdict']}, family {item['family']})")
            if item.get("panel_overlap"):
                ov = item["panel_overlap"]
                print(
                    f"  WARNING (shared panel overlap under SAFFRON): "
                    f"{ov['max_overlap_tasks']} shared tasks ({ov['max_overlap_ratio'] * 100:.1f}%) "
                    f"across {ov['overlapping_entries']} prior entries",
                    file=sys.stderr,
                )
        for item in res["skipped"]:
            pr_s = f"PR #{item['pr_number']} " if item.get("pr_number") is not None else ""
            print(f"skipped: {pr_s}{item['mutation_id']} ({item['reason']})")
        for item in res["refused"]:
            pr_s = f"PR #{item['pr_number']} " if item.get("pr_number") is not None else ""
            if item.get("reason") == "fdr_level_changed":
                ev_part = (
                    f"fragment E={item['e']}"
                    if "e" in item and item["e"] is not None
                    else f"fragment p={item.get('p', 1.0):.6f}"
                )
                print(
                    f"REFUSED: {pr_s}{item['mutation_id']} ({item['reason']}: "
                    f"family {item['family']} {item['algorithm']} threshold is now "
                    f"{item['alpha_now']:.6f}, {ev_part})",
                    file=sys.stderr,
                )
            elif item.get("reason") == "fdr_target_mismatch":
                print(
                    f"REFUSED: {pr_s}{item['mutation_id']} ({item['reason']}: "
                    f"family {item['family']} {item['algorithm']} target alpha is "
                    f"{item['expected_alpha']:g}, fragment used {item['fragment_alpha']:g})",
                    file=sys.stderr,
                )
            else:
                print(
                    f"REFUSED: {pr_s}{item['mutation_id']} ({item['reason']}: "
                    f"family {item['family']} has {item['remaining']:.4f} remaining, needs {item['needed']:.4f})",
                    file=sys.stderr,
                )
    return EXIT_REJECT if res["refused"] else EXIT_PASS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gateadapt", description="CI for agent changes")
    from . import __version__

    ap.add_argument("--version", action="version", version=f"gateadapt {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("admit", help="G0+G1 admission check on one mutation")
    p.add_argument("mutation", help="mutation file (.yaml/.json): id, kind, patch, scope")
    p.add_argument("--config", required=True, help="base config (.yaml/.json)")
    p.add_argument("--tasks", required=True, help="dev tasks (.jsonl)")
    p.add_argument("--probe", help="probe tasks (.jsonl), pre-commit transfer check")
    p.add_argument("--audit", help="frozen audit tasks (.jsonl)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="Python agent: 'file.py:function' or 'module:function'")
    g.add_argument("--cmd", dest="cmd_runner", metavar="CMD",
                   help="external command reading task+config JSON on stdin, printing score on stdout")
    p.add_argument("--reserve", help="consumable reserve tasks (.jsonl) for G2 synthesis rounds")
    p.add_argument("--generate", help="item synthesizer: 'file.py:function' or 'module:function'")
    p.add_argument("--wealth", type=float, help="family pool wealth (default: 2x alpha)")
    p.add_argument("--looks", type=int, default=4, help="looks per family pool (default 4)")
    p.add_argument("--items-per-round", type=int, default=24, help="fresh items per synthesis round")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--trials", type=int, default=1, help="paired trials per task, clustered by case (default 1)")
    p.add_argument("--budget-usd", type=float, metavar="USD",
                   help="hard pre-dispatch cumulative spend cap (USD); flushes cache and exits 4")
    p.add_argument("--max-call-cost-usd", type=float, metavar="USD",
                   help="conservative per-call cost ceiling (USD) required for --budget-usd with custom --run/--cmd")
    p.add_argument("--max-generate-cost-usd", type=float, metavar="USD",
                   help="conservative per-round cost ceiling (USD) required for --budget-usd with custom --generate")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", help="episode cache path (.json)")
    p.add_argument("--ledger", help="ledger path (.jsonl)")
    p.add_argument("--name", help="fixed cache run-name (default: run's name + a hash of its code)")
    p.add_argument("--code", action="append", metavar="PATH",
                   help="extra agent file or dir to hash into the cache key (repeatable)")
    p.add_argument("--workers", type=int, default=1, help="parallel worker threads for task runs (default 1)")
    p.add_argument("--abstain-ok", action="store_true", help="exit 0 on abstain instead of 3 (alias for --fail-on reject)")
    p.add_argument(
        "--fail-on",
        choices=("reject", "abstain", "never"),
        default=None,
        help="exit policy: abstain (default: REJECT=1, ABSTAIN=3), reject (REJECT=1, ABSTAIN=0), never (shadow mode: always 0)",
    )
    _add_pr_ledger_flags(p)
    _add_policy_flags(p)
    _add_report_flags(p)
    p.set_defaults(fn=cmd_admit)

    p = sub.add_parser(
        "compare",
        help="gate two pre-recorded eval runs (jsonl, csv, inspect, promptfoo, harbor, ctrf, junit)",
    )
    p.add_argument("baseline", help="baseline eval output file or Harbor job directory")
    p.add_argument("candidate", help="candidate eval output file or Harbor job directory")
    p.add_argument("--format", choices=SUPPORTED_FORMATS, default="auto",
                   help="eval log format (default: auto-detect)")
    p.add_argument("--scorer", help="scorer/metric name when a log has more than one")
    p.add_argument(
        "--metric",
        action="append",
        metavar="NAME[:MODE[:MARGIN]]",
        help="multi-metric spec (repeatable), e.g. accuracy:superiority or faithfulness:non-inferior:0.03",
    )
    p.add_argument(
        "--metric-policy",
        choices=("iut", "holm"),
        default=None,
        help="multi-metric decision rule: iut (conjunctive, full alpha per metric) or holm (Holm-Bonferroni across superiority metrics)",
    )
    p.add_argument("--tasks", help="optional tasks (.jsonl) to supply/override tags for scoping")
    p.add_argument("--scope", default="all", help="scope DSL expression (default: all)")
    p.add_argument("--probe-base", help="fresh probe baseline run (pre-commit transfer check)")
    p.add_argument("--probe-cand", help="fresh probe candidate run (pre-commit transfer check)")
    p.add_argument("--reserve-base", help="reserve baseline run for G2 synthesis rounds")
    p.add_argument("--reserve-cand", help="reserve candidate run for G2 synthesis rounds")
    p.add_argument("--id", help="change/PR id recorded in the ledger (default: candidate stem)")
    p.add_argument("--kind", default="prompt_patch", help="artifact kind (default: prompt_patch)")
    p.add_argument("--family", default="", help="shared alpha-budget family name")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--wealth", type=float, help="family pool wealth (default: 2x alpha)")
    p.add_argument("--looks", type=int, default=4, help="looks per family pool (default 4)")
    p.add_argument("--items-per-round", type=int, default=24, help="fresh items per synthesis round")
    p.add_argument("--min-n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ledger", help="ledger path (.jsonl) to record verdict and family budget")
    p.add_argument("--intersect", action="store_true",
                   help="pair on shared task ids instead of refusing mismatched sets")
    p.add_argument("--pass-k", type=int, metavar="K",
                   help="explicit k for informational pass@k and pass^k reporting on eligible binary tasks")
    p.add_argument(
        "--trials",
        dest="junit_trials",
        action="store_true",
        help="for JUnit XML input, treat repeated classname::name entries (e.g. pytest reruns) as paired trials instead of exiting 2",
    )
    p.add_argument(
        "--junit-time-as-latency",
        action="store_true",
        help="opt in to mapping JUnit testcase time (s) to latency_ms (off by default since pytest time includes fixture setup)",
    )
    p.add_argument("--abstain-ok", action="store_true", help="exit 0 on abstain instead of 3 (alias for --fail-on reject)")
    p.add_argument(
        "--fail-on",
        choices=("reject", "abstain", "never"),
        default=None,
        help="exit policy: abstain (default: REJECT=1, ABSTAIN=3), reject (REJECT=1, ABSTAIN=0), never (shadow mode: always 0)",
    )
    _add_pr_ledger_flags(p)
    _add_policy_flags(p)
    _add_report_flags(p)
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("sequence", help="admit a stream of mutations through one gate (G3 lifecycle)")
    p.add_argument("mutations", nargs="+", help="mutation files (.yaml/.json), processed in order")
    p.add_argument("--config", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--probe")
    p.add_argument("--audit")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--cmd", dest="cmd_runner", metavar="CMD")
    p.add_argument("--reserve")
    p.add_argument("--generate")
    p.add_argument("--wealth", type=float)
    p.add_argument("--looks", type=int, default=4)
    p.add_argument("--items-per-round", type=int, default=24)
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--trials", type=int, default=1, help="paired trials per task, clustered by case (default 1)")
    p.add_argument("--budget-usd", type=float, metavar="USD",
                   help="hard pre-dispatch cumulative spend cap (USD); flushes cache and exits 4")
    p.add_argument("--max-call-cost-usd", type=float, metavar="USD",
                   help="conservative per-call cost ceiling (USD) required for --budget-usd with custom --run/--cmd")
    p.add_argument("--max-generate-cost-usd", type=float, metavar="USD",
                   help="conservative per-round cost ceiling (USD) required for --budget-usd with custom --generate")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache")
    p.add_argument("--ledger")
    p.add_argument("--name")
    p.add_argument("--code", action="append", metavar="PATH")
    p.add_argument("--workers", type=int, default=1, help="parallel worker threads for task runs (default 1)")
    p.add_argument("--abstain-ok", action="store_true", help="exit 0 on abstain instead of 3 (alias for --fail-on reject)")
    p.add_argument(
        "--fail-on",
        choices=("reject", "abstain", "never"),
        default=None,
        help="exit policy: abstain (default: REJECT=1, ABSTAIN=3), reject (REJECT=1, ABSTAIN=0), never (shadow mode: always 0)",
    )
    _add_pr_ledger_flags(p)
    _add_policy_flags(p)
    _add_report_flags(p)
    p.set_defaults(fn=cmd_sequence)

    p = sub.add_parser("audit", help="re-measure committed mutations; revoke harm")
    p.add_argument("--config", required=True)
    p.add_argument("--tasks", required=True, help="tasks to re-measure on (.jsonl)")
    p.add_argument("--audit", help="frozen audit tasks (.jsonl) for the final read")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--cmd", dest="cmd_runner", metavar="CMD")
    p.add_argument("--ledger", help="ledger with committed artifacts (.jsonl)")
    p.add_argument(
        "--artifact",
        action="append",
        metavar="ID",
        help="re-audit only the specified committed artifact ID (repeatable; keeps full committed stack as context)",
    )
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--trials", type=int, default=1, help="paired trials per task, clustered by case (default 1)")
    p.add_argument("--budget-usd", type=float, metavar="USD",
                   help="hard pre-dispatch cumulative spend cap (USD); flushes cache and exits 4")
    p.add_argument("--max-call-cost-usd", type=float, metavar="USD",
                   help="conservative per-call cost ceiling (USD) required for --budget-usd with custom --run/--cmd")
    p.add_argument("--max-generate-cost-usd", type=float, metavar="USD",
                   help="conservative per-round cost ceiling (USD) required for --budget-usd with custom --generate")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache")
    p.add_argument("--name")
    p.add_argument("--code", action="append", metavar="PATH")
    p.add_argument("--workers", type=int, default=1, help="parallel worker threads for task runs (default 1)")
    _add_policy_flags(p)
    _add_report_flags(p)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser(
        "audit-multi",
        help="re-audit a committed multi-metric artifact directly from baseline/candidate eval logs",
    )
    p.add_argument("artifact_id", help="artifact ID committed in --ledger under a multi-metric policy")
    p.add_argument("baseline", help="audit baseline eval run")
    p.add_argument("candidate", help="audit candidate eval run")
    p.add_argument("--ledger", required=True, help="ledger with committed multi-metric artifact (.jsonl)")
    p.add_argument("--ledger-read-only", action="store_true", help="audit without writing revoke events to --ledger")
    p.add_argument("--tasks", help="tasks (.jsonl) supplying task tags for scoped artifacts")
    p.add_argument(
        "--format",
        choices=tuple(f for f in SUPPORTED_FORMATS if f != "junit"),
        default="auto",
        help="eval log format (default: auto)",
    )
    p.add_argument("--intersect", action="store_true", help="audit shared task IDs only")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-n", type=int, default=8)
    p.add_argument("--pass-k", type=int, metavar="K")
    _add_report_flags(p)
    p.set_defaults(fn=cmd_audit_multi)

    p = sub.add_parser("power", help="how many in-scope tasks a verdict needs (planning approximation)")
    p.add_argument("--effect", type=float, required=True, help="effect size, e.g. 0.10")
    p.add_argument("--base", type=float, default=0.5, help="base solve rate")
    p.add_argument("--rho", type=float, default=0.0, help="assumed paired arm correlation in [-1, 1] (default 0.0)")
    p.add_argument("--baseline", help="optional pilot baseline eval run to estimate empirical paired diff SD")
    p.add_argument("--candidate", help="optional pilot candidate eval run to estimate empirical paired diff SD")
    p.add_argument("--format", choices=SUPPORTED_FORMATS, default="auto", help="pilot eval format (default auto)")
    p.add_argument("--scorer", help="scorer name when pilot logs carry multiple scorers")
    p.add_argument("--bounds", metavar="LO:HI", default=None, help="declared score bounds LO:HI for non-[0, 1] scales")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--min-n", type=int, default=8, help="minimum-n floor (default 8; also floored at exact test minimum)")
    p.add_argument("--stat", choices=["z", "sign"], default="z")
    p.add_argument("--tasks", help="tasks (.jsonl) to compare have-vs-need")
    p.add_argument("--scope", help="scope DSL to count the in-scope region")
    p.set_defaults(fn=cmd_power)

    p = sub.add_parser("replay", help="replay the AutoHarness shipped history (zero compute)")
    p.add_argument("--model", choices=["9b", "27b", "both"], default="9b")
    p.add_argument("--autoharness", help="path to a local AutoHarness clone (default: bundled)")
    p.add_argument("--min-n", type=int, default=8)
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("init", help="copy the bundled examples into ./examples")
    p.add_argument("dir", nargs="?", default=".", help="target directory (default: .)")
    p.add_argument("--force", action="store_true", help="overwrite existing files")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser(
        "status", help="lifecycle state of every artifact in a ledger"
    )
    p.add_argument("--ledger", required=True, help="ledger to read (.jsonl)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(fn=cmd_status)

    p_led = sub.add_parser("ledger", help="cross-PR ledger maintenance commands")
    led_sub = p_led.add_subparsers(dest="ledger_cmd", required=True)
    p_m = led_sub.add_parser(
        "merge",
        help="replay PR ledger fragments into ledger.jsonl in merge order, refusing alpha overspend",
    )
    p_m.add_argument("fragments", nargs="+", help="fragment JSON files (in merge order) or directories")
    p_m.add_argument("--ledger", required=True, help="target ledger path (.jsonl)")
    p_m.add_argument("--wealth", type=float, help="override family alpha wealth cap")
    p_m.add_argument(
        "--delete-merged",
        action="store_true",
        help="delete fragment files that successfully merged",
    )
    p_m.add_argument(
        "--strict-panel-disjoint",
        action="store_true",
        help="refuse merging a SAFFRON fragment that reuses any task ID already recorded in the family",
    )
    p_m.add_argument("--json", action="store_true", help="machine-readable merge report")
    p_m.set_defaults(fn=cmd_ledger_merge)

    _safe_stdio()
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (InputError, AgentError, OSError) as e:
        if os.environ.get("GATEADAPT_DEBUG"):
            raise
        code = EXIT_AGENT if isinstance(e, AgentError) else EXIT_INPUT
        print(f"gateadapt: error: {e}", file=sys.stderr)
        return code


if __name__ == "__main__":
    sys.exit(main())
