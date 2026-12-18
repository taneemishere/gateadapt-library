"""Concurrent admits on one ledger must not overspend a family's budget.

Real OS processes, released together, each holding a Gate that loaded the
ledger before the race started. Without the ledger lock every process
spends against its stale startup view (the review saw 0.15 of 0.10).
"""

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"

WORKER = textwrap.dedent(
    """
    import sys, time
    sys.path.insert(0, sys.argv[4])
    from gateadapt import Gate, Mutation, Task
    ledger, i, t0 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    tasks = [Task(id=str(k), tags={}, data={}) for k in range(48)]
    g = Gate(run=lambda t, c: 0.0, dev=tasks, ledger_path=ledger)
    time.sleep(max(0.0, t0 - time.time()))
    d = g.admit({}, Mutation(id=f"m{i}", family="shared", patch={"x": i}, scope="all"))
    print(d.detail.get("reason"))
    """
)


def _race(tmp_path, n, prespent=None):
    ledger = tmp_path / "ledger.jsonl"
    if prespent is not None:
        ledger.write_text(json.dumps({"event": "look_spend", "family": "shared", "alpha": prespent}) + "\n", encoding="utf-8")
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    t0 = time.time() + 2.0
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(ledger), str(i), str(t0), str(SRC)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
        )
        for i in range(n)
    ]
    outs = [p.communicate(timeout=60) for p in procs]
    assert all(p.returncode == 0 for p in procs), [e for _, e in outs]
    reasons = [o.strip() for o, _ in outs]

    from gateadapt.ledger import pools_from_ledger

    return reasons, pools_from_ledger(ledger)["shared"]


def test_last_share_goes_to_exactly_one_process(tmp_path):
    reasons, pool = _race(tmp_path, 2, prespent=0.05)
    assert sorted(reasons) == ["family_budget_exhausted", "inconclusive"]
    assert abs(pool["spent"] - 0.10) < 1e-9


def test_eight_racing_processes_never_overspend(tmp_path):
    # wealth 0.10 at 0.05 a look funds exactly two unresolved looks
    reasons, pool = _race(tmp_path, 8)
    assert reasons.count("inconclusive") == 2
    assert reasons.count("family_budget_exhausted") == 6
    assert pool["spent"] <= 0.10 + 1e-9 and pool["looks"] == 2


def test_concurrent_multi_look_synthesis_never_overspends(tmp_path):
    """Two concurrent multi-look admissions (dev + synthesis rounds) sharing one
    ledger must never spend more than the 0.10 family wealth."""
    worker = textwrap.dedent(
        """
        import sys, time
        sys.path.insert(0, sys.argv[4])
        from gateadapt import Gate, Mutation, Task
        ledger, i, t0 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
        dev = [Task(id=f"d{k}") for k in range(12)]
        res = [Task(id=f"r{k}") for k in range(40)]
        g = Gate(run=lambda t, c: 0.0, dev=dev, reserve=res, items_per_round=10, ledger_path=ledger)
        time.sleep(max(0.0, t0 - time.time()))
        d = g.admit({}, Mutation(id=f"m{i}", family="shared", patch={"x": i}, scope="all"))
        print(d.detail.get("reason"))
        """
    )
    ledger = tmp_path / "ledger_multi.jsonl"
    # Pre-spend 0.025 (1 of 4 quarter-shares); each multi-look admission tries
    # to spend 0.075 (dev + 2 synthesis rounds), so only ONE can fit in 0.100.
    ledger.write_text(
        json.dumps({"event": "look_spend", "family": "shared", "alpha": 0.025}) + "\n",
        encoding="utf-8",
    )
    script = tmp_path / "worker_multi.py"
    script.write_text(worker, encoding="utf-8")
    t0 = time.time() + 1.5
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(ledger), str(i), str(t0), str(SRC)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        for i in range(2)
    ]
    outs = [p.communicate(timeout=60) for p in procs]
    assert all(p.returncode == 0 for p in procs), [e for _, e in outs]
    reasons = sorted(o.strip() for o, _ in outs)
    assert reasons == ["family_budget_exhausted", "inconclusive"]
    from gateadapt.ledger import pools_from_ledger

    pool = pools_from_ledger(ledger)["shared"]
    assert pool["spent"] <= 0.10 + 1e-9


def test_budget_denied_promotion_does_not_mutate_deferred_partner(tmp_path):
    """When a partner commit (which staged a G3 promotion) is denied for
    family budget under the ledger lock, the rolled-back deferred artifact must
    NOT retain a stale partner: a reused Gate and a reopened Gate must agree
    on the next admission instead of falsely revoking with partner_absent."""
    from gateadapt import Gate, Mutation, Task, Verdict
    from gateadapt.ledger import append_event

    dev = [Task(id=f"d{i}") for i in range(16)]
    probe = [Task(id=f"p{i}") for i in range(16)]
    ledger = tmp_path / "g3_budget_rollback.jsonl"

    drained = False

    def run(task, cfg):
        nonlocal drained
        a = bool(cfg.get("first"))
        b1 = bool(cfg.get("partner_denied"))
        b2 = bool(cfg.get("partner_ok"))
        # Simulate another process draining partner_denied's family budget mid-flight
        if b1 and not drained:
            drained = True
            append_event(ledger, {"event": "look_spend", "family": "fam_p1", "alpha": 0.10})
        if a and (b1 or b2):
            return 1.0
        if b1 or b2:
            return 0.75
        return 0.0

    m_first = Mutation(id="first", patch={"first": True}, scope="all", family="fam_a")
    m_p1 = Mutation(id="partner_denied", patch={"partner_denied": True}, scope="all", family="fam_p1")
    m_p2 = Mutation(id="partner_ok", patch={"partner_ok": True}, scope="all", family="fam_p2")

    g_reused = Gate(run=run, dev=dev, probe=probe, draws=1, ledger_path=str(ledger))
    assert g_reused.admit({}, m_first).verdict == Verdict.ABSTAIN_WITH_RECORD

    # m_p1 would commit + promote m_first, but fam_p1 was drained mid-flight -> budget abstain
    d_denied = g_reused.admit({}, m_p1)
    assert d_denied.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert d_denied.detail.get("reason") == "family_budget_exhausted"
    assert g_reused.deferred and g_reused.deferred[0][0].partner is None

    # Copy ledger so we can compare a reused Gate vs a freshly reopened Gate
    ledger_reopen = tmp_path / "g3_budget_reopen.jsonl"
    ledger_reopen.write_text(ledger.read_text(encoding="utf-8"), encoding="utf-8")

    # Next admission on reused Gate vs reopened Gate must produce identical state
    d_reused = g_reused.admit({}, m_p2)
    g_reopen = Gate(run=run, dev=dev, probe=probe, draws=1, ledger_path=str(ledger_reopen))
    d_reopen = g_reopen.admit({}, m_p2)

    assert d_reused.verdict == Verdict.COMMIT and d_reopen.verdict == Verdict.COMMIT
    assert g_reused.revoked == [] and g_reopen.revoked == []
    assert g_reused.artifact_state("first") == g_reopen.artifact_state("first")
    assert g_reused.artifact_state("first")["partner"] == "partner_ok"
