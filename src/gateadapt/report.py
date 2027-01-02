"""Machine-readable and CI-ready verdict formatters: JSON, Markdown, JUnit XML.

Designed for PR comments, ``$GITHUB_STEP_SUMMARY``, and CI test dashboards
(GitHub Actions, GitLab CI, Jenkins, CircleCI) with zero third-party deps.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from typing import Any

from .models import Decision, Verdict

_XML_INVALID_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _xml_safe(text: str) -> str:
    """Replace XML 1.0-illegal control characters and unpaired surrogates so
    ElementTree UTF-8 output is always well-formed."""
    return _XML_INVALID_RE.sub("\ufffd", text)

_VERDICT_LABELS = {
    Verdict.COMMIT: "COMMIT",
    Verdict.SCOPE_CORRECT: "SCOPE_CORRECT",
    Verdict.REJECT: "REJECT",
    Verdict.ABSTAIN_WITH_RECORD: "ABSTAIN",
}


def _as_list(decisions: Decision | Sequence[Decision]) -> list[Decision]:
    return [decisions] if isinstance(decisions, Decision) else list(decisions)


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _verdict_label(d: Decision) -> str:
    status = d.detail.get("status")
    if status in ("kept", "revoked", "starved"):
        return str(status).upper()
    if status == "unaudited_multi_metric":
        return "UNAUDITED (MULTI-METRIC)"
    return _VERDICT_LABELS.get(d.verdict, d.verdict.value.upper())


def _fmt_flipped_inline(flipped: dict[str, Any], wins: int = 0, losses: int = 0) -> str:
    fparts: list[str] = []
    if flipped.get("wins"):
        shown = ", ".join(f"`{tid}`" for tid in flipped["wins"])
        more = (
            f" (+{wins - len(flipped['wins'])} more)"
            if wins > len(flipped["wins"])
            else ""
        )
        fparts.append(f"wins: {shown}{more}")
    if flipped.get("losses"):
        shown = ", ".join(f"`{tid}`" for tid in flipped["losses"])
        more = (
            f" (+{losses - len(flipped['losses'])} more)"
            if losses > len(flipped["losses"])
            else ""
        )
        fparts.append(f"losses: {shown}{more}")
    return "; ".join(fparts)


def _fmt_flipped_plain(flipped: dict[str, Any], wins: int = 0, losses: int = 0) -> str:
    fparts: list[str] = []
    if flipped.get("wins"):
        shown = ", ".join(str(tid) for tid in flipped["wins"])
        more = f" (+{wins - len(flipped['wins'])} more)" if wins > len(flipped["wins"]) else ""
        fparts.append(f"wins=[{shown}{more}]")
    if flipped.get("losses"):
        shown = ", ".join(str(tid) for tid in flipped["losses"])
        more = f" (+{losses - len(flipped['losses'])} more)" if losses > len(flipped["losses"]) else ""
        fparts.append(f"losses=[{shown}{more}]")
    return "; ".join(fparts)


def _fdr_badge_text(det: dict[str, Any]) -> str | None:
    mult = det.get("multiplicity")
    if mult not in ("saffron", "e_lond"):
        return None
    fdr_info = det.get("fdr") or {}
    alg = "e-LOND" if mult == "e_lond" else "SAFFRON"
    alpha_t = det.get("alpha", fdr_info.get("alpha_t"))
    target = det.get("fdr_target", fdr_info.get("target_alpha"))
    fdr_hat = det.get("fdr_hat", fdr_info.get("fdr_hat"))
    step = det.get("fdr_step_index", fdr_info.get("step"))
    parts = [alg]
    if step is not None:
        parts.append(f"step #{step}")
    if isinstance(alpha_t, int | float):
        parts.append(f"α_t={alpha_t:.4f}")
    if mult == "e_lond":
        ev = det.get("e")
        eth = det.get("e_threshold")
        if ev is not None:
            ev_s = "∞" if ev == "inf" else f"{float(ev):.3f}"
            eth_s = "∞" if eth == "inf" else (f"{float(eth):.2f}" if isinstance(eth, int | float) else "?")
            parts.append(f"E={ev_s} (thresh {eth_s})")
    if isinstance(target, int | float):
        parts.append(f"target FDR {target:g}")
    if isinstance(fdr_hat, int | float):
        parts.append(f"fdr_hat={fdr_hat:.4f}")
    return " · ".join(parts)


def _summary_line(d: Decision) -> str:
    det = d.detail
    gr = det.get("guardrails") or {}
    if gr.get("breaches"):
        return "guardrail breach: " + "; ".join(b["message"] for b in gr["breaches"])
    probe_breaches = (det.get("probe") or {}).get("breaches")
    if probe_breaches:
        return "probe guardrail breach: " + "; ".join(b["message"] for b in probe_breaches)
    if det.get("status") == "unaudited_multi_metric":
        return str(det.get("warning") or "multi-metric artifact not audited by Gate.audit()")
    if det.get("mode") == "multi_metric" and "status" in det and "metrics" in det:
        rev = det.get("revoked_metrics") or []
        tail = f", revoked: {', '.join(rev)}" if rev else ""
        return f"multi-metric audit {det['status']} (n={det.get('n', 0)}{tail})"
    if det.get("mode") == "multi_metric" and "metrics" in det:
        pol = det.get("metric_policy", "iut")
        n_m = len(det["metrics"])
        wins = det.get("winning_metrics") or []
        blocks = det.get("blocking_metrics") or []
        rejs = det.get("rejected_metrics") or []
        if det.get("multiplicity") == "e_lond" and "e" in det:
            ev_s = "inf" if det["e"] == "inf" else f"{float(det['e']):.3f}"
            parts = [f"multi-metric ({pol}, {n_m} metrics, e-LOND)", f"composite E={ev_s}"]
        else:
            parts = [f"multi-metric ({pol}, {n_m} metrics)", f"composite p={det['p']:.4f}"]
        if rejs:
            parts.append("harm: " + ", ".join(rejs))
        elif blocks:
            parts.append("blocked by: " + ", ".join(blocks))
        elif wins:
            parts.append("passed: " + ", ".join(wins))
        return ", ".join(parts)
    if "region_n" in det:
        p_label = (
            f"p_NI={det['p']:.4f} (1-sided vs α/2={det['alpha']/2:.4f})"
            if det.get("mode") == "non_inferior" and "alpha" in det and det.get("multiplicity") != "e_lond"
            else f"p={det['p']:.4f}"
        )
        parts = [f"diff {det['diff']:+.3f}", p_label]
        if "ci" in det:
            lo, hi = det["ci"]
            lvl = det.get("ci_level", 0.95) * 100
            parts.append(f"{lvl:g}% CI [{lo:+.3f}, {hi:+.3f}]")
        if det.get("mode") == "non_inferior":
            parts.append(f"margin -{det['margin']:g}")
        parts.append(f"wins {det['wins']} / losses {det['losses']}")
        return ", ".join(parts)
    if "status" in det and "diff" in det:
        return f"{det['status']} (diff {det['diff']:+.3f}, n={det.get('n', 0)})"
    if det.get("reason") == "family_budget_exhausted":
        return f"family {det.get('family', '?')!r} exhausted its alpha budget"
    if "g0_violations" in det:
        return "; ".join(det["g0_violations"])
    return d.verdict.value


def format_json(
    decisions: Decision | Sequence[Decision],
    *,
    extra: dict[str, Any] | None = None,
) -> str:
    """Serialize one Decision (flat dict) or a sequence of Decisions as JSON."""
    if isinstance(decisions, Decision):
        blob = decisions.to_dict()
        if extra:
            blob = {**blob, **extra}
        return json.dumps(blob, sort_keys=True)
    blob = {"decisions": [d.to_dict() for d in decisions]}
    if extra:
        blob.update(extra)
    return json.dumps(blob, sort_keys=True)


def format_markdown(
    decisions: Decision | Sequence[Decision],
    *,
    title: str | None = None,
    marker: str | None = None,
    extra_lines: Sequence[str] | None = None,
) -> str:
    """Render a compact Markdown report for PR comments and CI job summaries."""
    items = _as_list(decisions)
    lines: list[str] = []
    if marker:
        lines.append(f"<!-- {marker} -->")
        lines.append("")
    lines.append(f"### {title or 'GateAdapt Report'}")
    lines.append("")

    if not items:
        lines.append("_No decisions recorded._")
        if extra_lines:
            lines.append("")
            lines.extend(extra_lines)
        return "\n".join(lines) + "\n"

    lines.append(
        "| Artifact | Verdict | Region | Paired Diff | CI | p-value | W / L | Probe |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")

    for d in items:
        det = d.detail
        label = _verdict_label(d)
        if det.get("provisional"):
            label = f"{label} (PROVISIONAL)"
        verdict = f"**{label}**"
        if det.get("mode") == "multi_metric" and "status" in det and "metrics" in det:
            if det.get("status") == "unaudited_multi_metric":
                region = "-"
                diff_s = f"`{det.get('metric_policy', 'iut')}` (unaudited: {len(det['metrics'])} metrics)"
            else:
                region = f"n={det.get('n', 0)}"
                n_ok = sum(1 for m in det["metrics"] if isinstance(m, dict) and not m.get("harm"))
                diff_s = f"`{det.get('metric_policy', 'iut')}` ({n_ok}/{len(det['metrics'])} ok)"
            ci_s = "-"
            p_s = "-"
            wl_s = "-"
            probe_s = "re-audit"
        elif det.get("mode") == "multi_metric" and "metrics" in det:
            dev_n = det.get("dev_n", det.get("region_n", 0))
            region = f"{det['region_n']}/{dev_n}"
            pol = det.get("metric_policy", "iut")
            n_pass = sum(1 for m in det["metrics"] if m.get("passed"))
            diff_s = f"`{pol}` ({n_pass}/{len(det['metrics'])} pass)"
            ci_s = "-"
            p_s = f"`{det['p']:.4f}`"
            wl_s = "-"
            if "caught_by" in det:
                probe_s = f"failed (`{det['caught_by']}`)"
            elif "transfer_probe" in det:
                probe_s = str(det["transfer_probe"])
            else:
                probe_s = "-"
        elif "region_n" in det:
            region = (
                f"fresh pool ({det['region_n']})"
                if det.get("decided_by") == "synthesis_pool"
                else f"{det['region_n']}/{det['dev_n']}"
            )
            diff_s = f"`{det['diff']:+.3f}`"
            if "ci" in det:
                lo, hi = det["ci"]
                lvl = det.get("ci_level", 0.95) * 100
                ci_s = f"{lvl:g}% `[{lo:+.3f}, {hi:+.3f}]`"
            else:
                ci_s = "-"
            p_s = f"`{det['p']:.4f}`"
            wl_s = f"{det['wins']} / {det['losses']}"
            if "caught_by" in det:
                pr = det.get("probe") or {}
                why = pr.get("reason") or det["caught_by"]
                probe_s = f"failed (`{why}`)"
            elif "transfer_probe" in det:
                probe_s = str(det["transfer_probe"])
            else:
                probe_s = "-"
        elif "status" in det:
            region = f"n={det.get('n', 0)}"
            diff_s = f"`{det.get('diff', 0.0):+.3f}`"
            ci_s = "-"
            p_s = "-"
            wl_s = "-"
            probe_s = "re-audit"
        else:
            region = "-"
            diff_s = "-"
            ci_s = "-"
            p_s = "-"
            wl_s = "-"
            probe_s = "-"

        lines.append(
            "| "
            + " | ".join(
                _escape_md_cell(c)
                for c in (f"`{d.artifact_id}`", verdict, region, diff_s, ci_s, p_s, wl_s, probe_s)
            )
            + " |"
        )

    if any(d.detail.get("provisional") for d in items):
        lines.append("")
        lines.append(
            "> **Provisional PR verdict** — evaluated read-only against `ledger.jsonl`. "
            "Final alpha budget and merge-order FDR replay run on merge to `main`."
        )

    for d in items:
        det = d.detail
        badge = _fdr_badge_text(det)
        if badge:
            lines.append("")
            lines.append(f"> **{badge}** (`{d.artifact_id}`)")
        ov = det.get("panel_overlap")
        if isinstance(ov, dict):
            arts = ", ".join(f"`{a}`" for a in (ov.get("overlapping_artifacts") or ())[:5])
            lines.append("")
            lines.append(
                f"> **Warning — shared panel overlap under SAFFRON (`{d.artifact_id}`):** "
                f"{ov.get('max_overlap_tasks', 0)} shared tasks "
                f"({ov.get('max_overlap_ratio', 0.0) * 100:.1f}%) across "
                f"{ov.get('overlapping_entries', 0)} prior family entries ({arts}). "
                "Reusing one panel across PRs creates long-range dependence; use disjoint panels "
                "or switch to `--multiplicity e-lond` / `--multiplicity alpha-pool`."
            )

    for d in items:
        det = d.detail
        if det.get("mode") == "multi_metric" and det.get("metrics") and "status" not in det:
            pol = det.get("metric_policy", "iut")
            is_elond = det.get("multiplicity") == "e_lond"
            lines.append("")
            alg_tag = ", e-LOND" if is_elond else (", SAFFRON" if det.get("multiplicity") == "saffron" else "")
            lines.append(
                f"#### Metrics for `{d.artifact_id}` (`{pol}`{alg_tag}, α={det.get('alpha', 0.05):.4g})"
            )
            lines.append("")
            if is_elond:
                lines.append("| Metric | Mode | Paired Diff | CI | Evidence | Threshold | Status |")
            else:
                lines.append("| Metric | Mode | Paired Diff | CI | p-value | Threshold | Status |")
            lines.append("|---|---|---|---|---|---|---|")
            for m in det["metrics"]:
                mode_s = (
                    f"NI `-{m['margin']:g}`"
                    if m["mode"] == "non_inferior"
                    else "superiority"
                )
                if "ci" in m:
                    lo, hi = m["ci"]
                    lvl = m.get("ci_level", 0.95) * 100
                    ci_cell = f"{lvl:g}% `[{lo:+.3f}, {hi:+.3f}]`"
                elif "ci_fragment" in m:
                    lo, hi = m["ci_fragment"]
                    lvl = m.get("ci_level_fragment", 0.95) * 100
                    ci_cell = f"{lvl:g}% `[{lo:+.3f}, {hi:+.3f}]` (fragment)"
                else:
                    ci_cell = "-"
                if is_elond:
                    ev = m.get("e", 0.0)
                    ev_s = "∞" if ev == "inf" else f"{float(ev):.3f}"
                    p_cell = f"E=`{ev_s}` (p=`{m['p']:.4f}`)"
                    eth = m.get("e_threshold")
                    eth_s = "∞" if eth == "inf" else (f"{float(eth):.2f}" if isinstance(eth, int | float) else "-")
                    th_cell = f"E≥`{eth_s}`"
                else:
                    p_cell = (
                        f"`{m['p']:.4f}` (Holm `{m['p_adjusted']:.4f}`)"
                        if "p_adjusted" in m
                        else f"`{m['p']:.4f}`"
                    )
                    if m["mode"] == "non_inferior":
                        th_cell = f"`{m['alpha_threshold']:.4f}` (α/2)"
                    else:
                        th_cell = f"`{m['alpha_threshold']:.4f}`"
                st_cell = (
                    "**REJECT**"
                    if m.get("rejected")
                    else ("**PASS**" if m.get("passed") else "BLOCK")
                )
                lines.append(
                    "| "
                    + " | ".join(
                        _escape_md_cell(c)
                        for c in (
                            f"`{m['name']}`",
                            mode_s,
                            f"`{m['diff']:+.3f}`",
                            ci_cell,
                            p_cell,
                            th_cell,
                            st_cell,
                        )
                    )
                    + " |"
                )

    # Per-artifact actionable details (narrowing, hints, flipped tasks, lifecycle)
    details: list[str] = []
    for d in items:
        det = d.detail
        prefix = f"- **`{d.artifact_id}`:** "
        if "heterogeneity" in det:
            h = det["heterogeneity"]
            details.append(
                f"{prefix}narrowed scope to `{det['narrowed_scope']}` "
                f"(in `{h['diff_in']:+.3f}` on n={h['n_in']}, out `{h['diff_out']:+.3f}` on n={h['n_out']})"
            )
        if "synthesis_rounds" in det:
            r_parts = []
            for r in det["synthesis_rounds"]:
                if "reason" in r:
                    r_parts.append(f"r{r['k']}: {r['reason']}")
                else:
                    r_parts.append(
                        f"r{r['k']}: pool {r['test_n']}, diff `{r['diff']:+.3f}`, p={r['p']:.4f} ({r['verdict']})"
                    )
            details.append(f"{prefix}synthesis rounds: " + "; ".join(r_parts))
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
                parts.append(f"~{n['need']} more {what} at +/-{n['at_effect']:.2f}")
            details.append(
                f"{prefix}underpowered (have {n['have']} in-scope; need " + "; ".join(parts) + ")"
            )
        ni_feas = det.get("ni_feasibility")
        if isinstance(ni_feas, dict) and not ni_feas.get("zero_diff_feasible", True):
            method = ni_feas.get("method", "non_inferior")
            min_m = ni_feas.get("min_margin_at_n")
            min_n = ni_feas.get("min_n_for_margin")
            margin_v = ni_feas.get("margin")
            n_v = ni_feas.get("n")
            if isinstance(min_m, int | float) and min_m < 1.0:
                at_n_msg = f"need margin > `{min_m:.4f}` at n={n_v}"
            else:
                at_n_msg = f"no margin < 1.0 is certifiable at n={n_v}"
            n_msg = f" or n >= {min_n} for margin `{margin_v:g}`" if min_n is not None else ""
            details.append(
                f"{prefix}margin `{margin_v:g}` is infeasible under `{method}` at n={n_v} "
                f"(even at zero diff); {at_n_msg}{n_msg}"
            )
        if det.get("reason") == "family_budget_exhausted":
            details.append(
                f"{prefix}family `{det.get('family', '?')}` spent its alpha budget on unresolved looks; "
                "raise `--wealth` or start a new family"
            )
        for v in det.get("g0_violations", []):
            details.append(f"{prefix}G0 violation: {v}")
        if "caught_by" in det:
            pr = det.get("probe") or {}
            if pr.get("reason"):
                details.append(
                    f"{prefix}transfer probe failed (`{pr['reason']}`: probe diff "
                    f"`{pr['diff']:+.3f}` on {pr['n']} items)"
                )
            for b in pr.get("breaches") or []:
                details.append(
                    f"{prefix}**probe guardrail breach** (`{b['rule']}`): {b['message']}"
                )
        if det.get("mode") == "non_inferior":
            a_note = (
                f", 1-sided p_NI vs α/2={det['alpha'] / 2:.4f}"
                if "alpha" in det and det.get("multiplicity") != "e_lond"
                else ""
            )
            details.append(f"{prefix}non-inferiority mode (margin `-{det['margin']:g}`{a_note})")
        if det.get("bounds"):
            lo_b, hi_b = det["bounds"]
            details.append(f"{prefix}declared score bounds: `[{lo_b:g}, {hi_b:g}]`")
        if det.get("status") == "unaudited_multi_metric":
            details.append(f"{prefix}**warning:** {det.get('warning', 'multi-metric artifact not audited')}")
        if "guardrails" in det:
            gr = det["guardrails"]
            gm = gr.get("metrics") or {}
            gparts = []
            if "cost_usd" in gm:
                c = gm["cost_usd"]
                pct = f" ({c['pct_change']:+.1f}%)" if "pct_change" in c else ""
                vs = f" vs `${c['base_mean']:.4f}`" if "base_mean" in c else ""
                gparts.append(f"cost `${c['cand_mean']:.4f}`{vs}{pct}")
            if "p95_latency_ms" in gm:
                la = gm["p95_latency_ms"]
                pct = f" ({la['pct_change']:+.1f}%)" if "pct_change" in la else ""
                vs = f" vs `{la['base_p95']:.1f}ms`" if "base_p95" in la else ""
                gparts.append(f"p95 latency `{la['cand_p95']:.1f}ms`{vs}{pct}")
            if gparts:
                details.append(f"{prefix}guardrails: " + ", ".join(gparts))
            for b in gr.get("breaches") or []:
                details.append(f"{prefix}**guardrail breach** (`{b['rule']}`): {b['message']}")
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
                tparts.append(f"pass@{pk['k']} `{pk['cand']:.3f}` vs `{pk['base']:.3f}`")
            if "pass_power_k" in tr:
                pp = tr["pass_power_k"]
                tparts.append(f"pass^{pp['k']} `{pp['cand']:.3f}` vs `{pp['base']:.3f}`")
            if tr.get("pass_k_skipped_reason"):
                tparts.append(f"note: {tr['pass_k_skipped_reason']}")
            details.append(f"{prefix}trials: " + ", ".join(tparts))
        if "pairing" in det:
            pr = det["pairing"]
            details.append(
                f"{prefix}paired {pr['paired']} shared tasks "
                f"(dropped {pr['only_base']} baseline-only, {pr['only_cand']} candidate-only)"
            )
        for ev in det.get("lifecycle", []):
            if ev["event"] == "promote":
                details.append(
                    f"{prefix}promoted deferred `{ev['artifact_id']}` "
                    f"(conditional gain `+{ev['gain']:.3f}` with `{ev['partner']}`)"
                )
            elif ev["event"] == "interaction":
                details.append(
                    f"{prefix}interaction detected `{ev['pair']}` (gain `{ev['gain']:+.3f}`)"
                )
            elif ev["event"] == "revoke":
                details.append(
                    f"{prefix}revoked `{ev['artifact_id']}` (`{ev['reason']}`)"
                )

    if details:
        lines.append("")
        lines.extend(details)

    # Collapsible per-metric & single-metric flipped tasks and power-gap hints
    collapsible_blocks: list[str] = []
    for d in items:
        det = d.detail
        flip_lines: list[str] = []
        if det.get("mode") == "multi_metric" and det.get("metrics"):
            for m in det["metrics"]:
                if not isinstance(m, dict):
                    continue
                m_fl = m.get("flipped") or {}
                if m_fl.get("wins") or m_fl.get("losses"):
                    txt = _fmt_flipped_inline(m_fl, m.get("wins", 0), m.get("losses", 0))
                    flip_lines.append(f"- **`{m['name']}`**: {txt}")
        else:
            flipped = det.get("flipped") or {}
            if flipped.get("wins") or flipped.get("losses"):
                txt = _fmt_flipped_inline(flipped, det.get("wins", 0), det.get("losses", 0))
                flip_lines.append(f"- {txt}")
        if flip_lines:
            collapsible_blocks.append(
                f"<details>\n<summary>Flipped tasks for <code>{d.artifact_id}</code></summary>\n\n"
                + "\n".join(flip_lines)
                + "\n\n</details>"
            )
    if collapsible_blocks:
        lines.append("")
        lines.extend(collapsible_blocks)

    if extra_lines:
        lines.append("")
        lines.extend(extra_lines)
    return _SURROGATE_RE.sub("\ufffd", "\n".join(lines) + "\n")


def format_junit(
    decisions: Decision | Sequence[Decision],
    *,
    suite_name: str = "gateadapt",
) -> str:
    """Render decisions as standard JUnit XML for CI test dashboards.

    - COMMIT / SCOPE_CORRECT / kept -> passed testcase
    - REJECT / revoked              -> <failure>
    - ABSTAIN / starved             -> <skipped> (inconclusive, not a pass)
    - Multi-metric verdicts emit additional per-metric <testcase> entries so
      CI test trees show which metric passed, blocked, or harmed.
    - Guardrail breaches emit dedicated guardrail <testcase> failure entries.
    """
    items = _as_list(decisions)
    root = ET.Element("testsuites")
    total_tests = 0
    failures = 0
    skipped = 0
    safe_suite = _xml_safe(suite_name)
    suite = ET.SubElement(
        root,
        "testsuite",
        {"name": safe_suite, "tests": "0", "failures": "0", "errors": "0", "skipped": "0"},
    )

    for d in items:
        det = d.detail
        status = det.get("status")
        total_tests += 1
        tc = ET.SubElement(
            suite, "testcase", {"classname": safe_suite, "name": _xml_safe(d.artifact_id)}
        )
        summary = _xml_safe(_summary_line(d))
        flipped_note = _fmt_flipped_plain(
            det.get("flipped") or {}, det.get("wins", 0), det.get("losses", 0)
        )
        body_text = f"{summary}\nflipped: {flipped_note}" if flipped_note else summary

        is_fail = status == "revoked" or (status is None and d.verdict == Verdict.REJECT)
        is_skip = status in ("starved", "unaudited_multi_metric") or (
            status is None and d.verdict == Verdict.ABSTAIN_WITH_RECORD
        )

        if is_fail:
            failures += 1
            ftype = "gateadapt.revoked" if status == "revoked" else "gateadapt.reject"
            el = ET.SubElement(tc, "failure", {"type": ftype, "message": summary})
            el.text = _xml_safe(body_text)
        elif is_skip:
            skipped += 1
            stype = (
                "gateadapt.starved"
                if status == "starved"
                else ("gateadapt.unaudited" if status == "unaudited_multi_metric" else "gateadapt.abstain")
            )
            ET.SubElement(tc, "skipped", {"type": stype, "message": summary})

        sysout = ET.SubElement(tc, "system-out")
        sysout.text = _xml_safe(f"verdict={_verdict_label(d)} | {body_text}")

        # Per-metric <testcase> entries for multi-metric verdicts
        if det.get("mode") == "multi_metric" and isinstance(det.get("metrics"), list):
            for m in det["metrics"]:
                if not isinstance(m, dict) or "name" not in m:
                    continue
                total_tests += 1
                m_name = str(m["name"])
                mtc = ET.SubElement(
                    suite,
                    "testcase",
                    {
                        "classname": f"{safe_suite}.metric",
                        "name": _xml_safe(f"{d.artifact_id}::{m_name}"),
                    },
                )
                lo, hi = m.get("ci", [0.0, 0.0])
                m_parts = [f"mode={m.get('mode')}", f"diff={m.get('diff', 0.0):+.4f}"]
                if "p" in m:
                    m_parts.append(f"p={m['p']:.4f}")
                if "e" in m:
                    m_parts.append(f"e={m['e']}")
                m_parts.append(f"ci=[{lo:+.4f}, {hi:+.4f}]")
                m_fl = _fmt_flipped_plain(m.get("flipped") or {}, m.get("wins", 0), m.get("losses", 0))
                if m_fl:
                    m_parts.append(f"flipped: {m_fl}")
                m_msg = _xml_safe(", ".join(m_parts))

                if m.get("rejected") or m.get("harm"):
                    failures += 1
                    fel = ET.SubElement(
                        mtc, "failure", {"type": "gateadapt.metric_harm", "message": m_msg}
                    )
                    fel.text = m_msg
                elif not m.get("passed", True):
                    skipped += 1
                    ET.SubElement(
                        mtc, "skipped", {"type": "gateadapt.metric_blocked", "message": m_msg}
                    )
                msys = ET.SubElement(mtc, "system-out")
                msys.text = m_msg

        # Dedicated guardrail <testcase> entries for guardrail breaches
        all_breaches: list[tuple[str, dict[str, Any]]] = []
        for b in (det.get("guardrails") or {}).get("breaches") or ():
            all_breaches.append(("dev", b))
        for b in (det.get("probe") or {}).get("breaches") or ():
            all_breaches.append(("probe", b))
        for stage, b in all_breaches:
            total_tests += 1
            failures += 1
            rule = str(b.get("rule", "guardrail"))
            b_msg = _xml_safe(str(b.get("message", rule)))
            gtc = ET.SubElement(
                suite,
                "testcase",
                {
                    "classname": f"{safe_suite}.guardrail",
                    "name": _xml_safe(f"{d.artifact_id}::{stage}:{rule}"),
                },
            )
            gel = ET.SubElement(
                gtc, "failure", {"type": f"gateadapt.guardrail.{rule}", "message": b_msg}
            )
            gel.text = b_msg

    suite.set("tests", str(total_tests))
    suite.set("failures", str(failures))
    suite.set("skipped", str(skipped))
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
