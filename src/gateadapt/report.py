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
    return _VERDICT_LABELS.get(d.verdict, d.verdict.value.upper())


def _summary_line(d: Decision) -> str:
    det = d.detail
    gr = det.get("guardrails") or {}
    if gr.get("breaches"):
        return "guardrail breach: " + "; ".join(b["message"] for b in gr["breaches"])
    probe_breaches = (det.get("probe") or {}).get("breaches")
    if probe_breaches:
        return "probe guardrail breach: " + "; ".join(b["message"] for b in probe_breaches)
    if det.get("mode") == "multi_metric" and "metrics" in det:
        pol = det.get("metric_policy", "iut")
        n_m = len(det["metrics"])
        wins = det.get("winning_metrics") or []
        blocks = det.get("blocking_metrics") or []
        rejs = det.get("rejected_metrics") or []
        parts = [f"multi-metric ({pol}, {n_m} metrics)", f"composite p={det['p']:.4f}"]
        if rejs:
            parts.append("harm: " + ", ".join(rejs))
        elif blocks:
            parts.append("blocked by: " + ", ".join(blocks))
        elif wins:
            parts.append("passed: " + ", ".join(wins))
        return ", ".join(parts)
    if "region_n" in det:
        parts = [f"diff {det['diff']:+.3f}", f"p={det['p']:.4f}"]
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
        if det.get("mode") == "multi_metric" and "metrics" in det:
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
            "Final alpha budget check runs on merge to `main`."
        )

    for d in items:
        det = d.detail
        if det.get("mode") == "multi_metric" and det.get("metrics"):
            pol = det.get("metric_policy", "iut")
            lines.append("")
            lines.append(f"#### Metrics for `{d.artifact_id}` (`{pol}`, α={det.get('alpha', 0.05):g})")
            lines.append("")
            lines.append("| Metric | Mode | Paired Diff | CI | p-value | Threshold | Status |")
            lines.append("|---|---|---|---|---|---|---|")
            for m in det["metrics"]:
                mode_s = (
                    f"NI `-{m['margin']:g}`"
                    if m["mode"] == "non_inferior"
                    else "superiority"
                )
                lo, hi = m["ci"]
                lvl = m.get("ci_level", 0.95) * 100
                ci_cell = f"{lvl:g}% `[{lo:+.3f}, {hi:+.3f}]`"
                p_cell = (
                    f"`{m['p']:.4f}` (Holm `{m['p_adjusted']:.4f}`)"
                    if "p_adjusted" in m
                    else f"`{m['p']:.4f}`"
                )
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
            details.append(f"{prefix}non-inferiority mode (margin `-{det['margin']:g}`)")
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
            details.append(f"{prefix}trials: " + ", ".join(tparts))
        if "pairing" in det:
            pr = det["pairing"]
            details.append(
                f"{prefix}paired {pr['paired']} shared tasks "
                f"(dropped {pr['only_base']} baseline-only, {pr['only_cand']} candidate-only)"
            )
        flipped = det.get("flipped") or {}
        if flipped.get("wins") or flipped.get("losses"):
            fparts = []
            if flipped.get("wins"):
                shown = ", ".join(f"`{tid}`" for tid in flipped["wins"])
                more = f" (+{det.get('wins', len(flipped['wins'])) - len(flipped['wins'])} more)" if det.get("wins", 0) > len(flipped["wins"]) else ""
                fparts.append(f"wins: {shown}{more}")
            if flipped.get("losses"):
                shown = ", ".join(f"`{tid}`" for tid in flipped["losses"])
                more = f" (+{det.get('losses', len(flipped['losses'])) - len(flipped['losses'])} more)" if det.get("losses", 0) > len(flipped["losses"]) else ""
                fparts.append(f"losses: {shown}{more}")
            details.append(f"{prefix}flipped tasks: " + "; ".join(fparts))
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

    COMMIT / SCOPE_CORRECT / kept -> passed testcase
    REJECT / revoked              -> <failure>
    ABSTAIN / starved             -> <skipped> (inconclusive, not a pass)
    """
    items = _as_list(decisions)
    root = ET.Element("testsuites")
    failures = 0
    skipped = 0
    safe_suite = _xml_safe(suite_name)
    suite = ET.SubElement(
        root,
        "testsuite",
        {"name": safe_suite, "tests": str(len(items)), "failures": "0", "errors": "0", "skipped": "0"},
    )

    for d in items:
        det = d.detail
        status = det.get("status")
        tc = ET.SubElement(
            suite, "testcase", {"classname": safe_suite, "name": _xml_safe(d.artifact_id)}
        )
        summary = _xml_safe(_summary_line(d))

        is_fail = status == "revoked" or (status is None and d.verdict == Verdict.REJECT)
        is_skip = status == "starved" or (
            status is None and d.verdict == Verdict.ABSTAIN_WITH_RECORD
        )

        if is_fail:
            failures += 1
            ftype = "revoked" if status == "revoked" else "reject"
            el = ET.SubElement(tc, "failure", {"type": ftype, "message": summary})
            el.text = summary
        elif is_skip:
            skipped += 1
            stype = "starved" if status == "starved" else "abstain"
            ET.SubElement(tc, "skipped", {"type": stype, "message": summary})

        sysout = ET.SubElement(tc, "system-out")
        sysout.text = _xml_safe(f"verdict={_verdict_label(d)} | {summary}")

    suite.set("failures", str(failures))
    suite.set("skipped", str(skipped))
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
