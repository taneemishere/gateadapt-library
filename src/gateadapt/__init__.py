"""GateAdapt, CI for agent changes.

User supplies:
  - run(task, config) -> score        (their agent)
  - tasks with tags, split into dev / probe / audit decks
  - a Mutation: id, kind, patch, deterministic scope

Gate answers COMMIT, REJECT, ABSTAIN_WITH_RECORD, or SCOPE_CORRECT,
each backed by paired evidence on the declared region only.
"""

from importlib.metadata import PackageNotFoundError, version

from .adapters import (
    EvalScore,
    command_run,
    compare_runs,
    detect_format,
    load_eval_run,
    load_eval_run_multi,
)
from .decks import Deck, HonestyViolation, dump_tasks, load_tasks
from .gate import Gate, g0_check
from .guardrails import Guardrails, evaluate_guardrails
from .ledger import (
    build_fragment,
    check_panel_overlap,
    committed_from_ledger,
    fragment_filename,
    fragment_key,
    merge_fragments,
    panel_fingerprint,
    read_fragment,
    read_ledger,
    write_fragment,
)
from .live import contains, exact_match, live_run, llm_generate, llm_judge, predicate
from .models import (
    ArtifactKind,
    Decision,
    DeckRole,
    FeatureSpec,
    LifecycleState,
    Mutation,
    Task,
    Verdict,
)
from .multimetric import (
    MetricSpec,
    audit_multi_metric,
    audit_multi_metric_runs,
    evaluate_multi_metric,
    parse_metric_spec,
)
from .multiplicity import ADDIS, ELOND, SAFFRON, AlphaPool, OnlineFDRPool
from .report import format_json, format_junit, format_markdown
from .scope import evaluate, infer_spec, parse, validate
from .stats import (
    ConditionalResult,
    PairedResult,
    betting_inferiority_e,
    betting_ni_e,
    betting_superiority_e,
    eval_pair,
    eval_pair_trials,
    inferiority_p,
    min_exact_n,
    non_inferiority_feasibility,
    non_inferiority_needed,
    non_inferiority_p,
    parse_bounds,
    pass_at_k,
    pass_power_k,
    sign_flip_ci,
    sign_flip_p,
    sign_needed,
    sign_test_p,
    tasks_needed,
)

try:
    __version__ = version("gateadapt")
except PackageNotFoundError:
    __version__ = "0.0.0"  # source tree, never installed

__all__ = [
    "Gate",
    "Mutation",
    "Task",
    "Verdict",
    "LifecycleState",
    "Decision",
    "ArtifactKind",
    "DeckRole",
    "Deck",
    "FeatureSpec",
    "HonestyViolation",
    "PairedResult",
    "ConditionalResult",
    "AlphaPool",
    "OnlineFDRPool",
    "SAFFRON",
    "ELOND",
    "ADDIS",
    "MetricSpec",
    "parse_metric_spec",
    "evaluate_multi_metric",
    "audit_multi_metric",
    "audit_multi_metric_runs",
    "load_tasks",
    "dump_tasks",
    "g0_check",
    "evaluate",
    "parse",
    "validate",
    "infer_spec",
    "eval_pair",
    "eval_pair_trials",
    "betting_ni_e",
    "betting_inferiority_e",
    "betting_superiority_e",
    "parse_bounds",
    "min_exact_n",
    "sign_flip_p",
    "sign_flip_ci",
    "pass_at_k",
    "pass_power_k",
    "inferiority_p",
    "non_inferiority_feasibility",
    "non_inferiority_p",
    "non_inferiority_needed",
    "sign_needed",
    "sign_test_p",
    "tasks_needed",
    "Guardrails",
    "evaluate_guardrails",
    "read_ledger",
    "committed_from_ledger",
    "panel_fingerprint",
    "check_panel_overlap",
    "fragment_key",
    "fragment_filename",
    "build_fragment",
    "write_fragment",
    "read_fragment",
    "merge_fragments",
    "live_run",
    "exact_match",
    "contains",
    "predicate",
    "llm_judge",
    "llm_generate",
    "EvalScore",
    "detect_format",
    "load_eval_run",
    "load_eval_run_multi",
    "compare_runs",
    "command_run",
    "format_json",
    "format_markdown",
    "format_junit",
]


def __getattr__(name: str):
    if name == "SaffronPool":
        from . import multiplicity

        return multiplicity.SaffronPool
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
