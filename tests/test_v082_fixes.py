"""Regression tests for v0.8.2 first-contact fixes:
- Inspect AI native Zstandard (.eval ZIP method 93) reading + clean InputError on bad compression
- promptfoo --repeat task grouping without silent n inflation (JSON & JSONL)
- Per-trial telemetry completeness across Inspect, promptfoo, and Harbor multi-trial logs
- Non-inferiority feasibility hint on ABSTAIN (stats, CLI, Markdown)
- GitHub Action pass-k input forwarding
"""

from __future__ import annotations

import io
import json
import os
import re
import struct
import subprocess
import sys
import textwrap
import types
import zipfile
import zlib
from pathlib import Path

import pytest
import yaml

from gateadapt import (
    Guardrails,
    Verdict,
    compare_runs,
    detect_format,
    format_markdown,
    load_eval_run,
    non_inferiority_feasibility,
    non_inferiority_needed,
    tasks_needed,
)
from gateadapt.cli import main
from gateadapt.errors import InputError
from gateadapt.stats import eval_pair, eval_pair_trials

ROOT = Path(__file__).resolve().parent.parent


def _compress_zstd(raw: bytes, *, streaming: bool = False) -> bytes:
    """Compress bytes with Python 3.14+ stdlib compression.zstd or zstandard."""
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]
    except ImportError:
        stdlib_zstd = None
    if stdlib_zstd is not None:
        if streaming:
            cctx = stdlib_zstd.ZstdCompressor()
            return cctx.compress(raw) + cctx.flush()
        return stdlib_zstd.compress(raw)
    import zstandard

    cctx = zstandard.ZstdCompressor()
    if streaming:
        # Streaming frame with no content size header (exercises stream_reader)
        buf = io.BytesIO()
        with cctx.stream_writer(buf, closefd=False) as w:
            w.write(raw)
        return buf.getvalue()
    return cctx.compress(raw)


def _write_raw_zip(
    path: Path, entries: list[tuple[str, bytes, int, int | None]], *, raw_payload: bool = False
) -> Path:
    """Write a minimal valid ZIP archive with explicit compression method per entry.

    Each entry is ``(filename, raw_uncompressed_bytes, compress_method, override_crc)``.
    Method 93 compresses with Zstandard (streaming frame without content size when
    filename ends with ``_stream.json``, single-shot frame otherwise) unless
    ``raw_payload=True`` (used to inject corrupt method-93 bytes).
    """
    local_parts: list[bytes] = []
    central_parts: list[bytes] = []
    offset = 0
    for fname, raw, method, override_crc in entries:
        name_b = fname.encode("utf-8")
        crc = (zlib.crc32(raw) & 0xFFFFFFFF) if override_crc is None else override_crc
        if raw_payload:
            comp = raw
        elif method == 0:
            comp = raw
        elif method == 8:
            co = zlib.compressobj(6, zlib.DEFLATED, -zlib.MAX_WBITS)
            comp = co.compress(raw) + co.flush()
        elif method == 93:
            comp = _compress_zstd(raw, streaming=fname.endswith("_stream.json"))
        else:
            comp = raw

        local_hdr = struct.pack(
            "<4s5H3I2H",
            b"PK\x03\x04",
            20,  # version needed
            0,  # flags
            method,
            0,  # mod time
            0,  # mod date
            crc,
            len(comp),
            len(raw),
            len(name_b),
            0,  # extra len
        )
        local_parts.append(local_hdr + name_b + comp)

        central_hdr = struct.pack(
            "<4s6H3I5H2I",
            b"PK\x01\x02",
            20,  # version made by
            20,  # version needed
            0,  # flags
            method,
            0,
            0,
            crc,
            len(comp),
            len(raw),
            len(name_b),
            0,
            0,
            0,
            0,
            0,
            offset,
        )
        central_parts.append(central_hdr + name_b)
        offset += len(local_hdr) + len(name_b) + len(comp)

    cd_bytes = b"".join(central_parts)
    eocd = struct.pack(
        "<4s4H2IH",
        b"PK\x05\x06",
        0,
        0,
        len(entries),
        len(entries),
        len(cd_bytes),
        offset,
        0,
    )
    path.write_bytes(b"".join(local_parts) + cd_bytes + eocd)
    return path


# ---------------------------------------------------------------------------
# 1. Inspect AI native Zstandard (.eval ZIP method 93)
# ---------------------------------------------------------------------------


def test_inspect_zstandard_eval_archive_single_and_streaming(tmp_path: Path, capsys):
    def make_eval(p: Path, score_val: str) -> Path:
        entries: list[tuple[str, bytes, int, int | None]] = [
            ("header.json", json.dumps({"status": "success"}).encode("utf-8"), 93, None)
        ]
        for i in range(10):
            for ep in (1, 2, 3):
                sample = {
                    "id": f"task-{i}",
                    "epoch": ep,
                    "scores": {"match": {"value": score_val}},
                    "metadata": {"domain": "math", "cost_usd": 0.01},
                    "total_time": 1.25,
                }
                suffix = "_stream.json" if ep == 3 else ".json"
                entries.append(
                    (f"samples/task-{i}_epoch_{ep}{suffix}", json.dumps(sample).encode("utf-8"), 93, None)
                )
        return _write_raw_zip(p, entries)

    base = make_eval(tmp_path / "base.eval", "I")
    cand = make_eval(tmp_path / "cand.eval", "C")
    assert detect_format(base) == "inspect"

    loaded = load_eval_run(cand)
    assert len(loaded) == 10
    assert loaded["task-0"].trials == (1.0, 1.0, 1.0)
    assert loaded["task-0"].cost_usd == pytest.approx(0.01)
    assert loaded["task-0"].latency_ms == pytest.approx(1250.0)

    rc = main(["compare", str(base), str(cand), "--max-cost", "0.02"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "verdict: commit" in out
    assert "3 trials/task (30 total, task-clustered)" in out
    assert "pass@3 1.000 vs 0.000" in out


def test_inspect_bad_compression_and_corrupt_zstd_exit_2(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
):
    # Unsupported ZIP compression method 99 -> InputError (exit 2), never raw NotImplementedError
    bad_method = _write_raw_zip(
        tmp_path / "bad_method.eval",
        [("header.json", b'{"status":"success"}', 99, None)],
    )
    with pytest.raises(InputError, match="unsupported ZIP compression method 99") as exc_info:
        load_eval_run(bad_method, fmt="inspect")
    assert "corrupt header.json" not in str(exc_info.value)

    rc = main(["compare", str(bad_method), str(bad_method), "--format", "inspect"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "unsupported ZIP compression" in err
    assert "corrupt header.json" not in err

    # Corrupt CRC on method 93 -> InputError (exit 2)
    bad_crc = _write_raw_zip(
        tmp_path / "bad_crc.eval",
        [("header.json", b'{"status":"success"}', 93, 0xDEADBEEF)],
    )
    with pytest.raises(InputError, match="CRC-32 mismatch|Bad CRC"):
        load_eval_run(bad_crc, fmt="inspect")

    # Corrupt method-93 Zstandard payload -> InputError (exit 2), never exit 1
    bad_zstd = _write_raw_zip(
        tmp_path / "bad_zstd.eval",
        [("header.json", b"not-a-valid-zstd-frame", 93, None)],
        raw_payload=True,
    )
    rc_bad = main(["compare", str(bad_zstd), str(bad_zstd), "--format", "inspect"])
    err_bad = capsys.readouterr().err
    assert rc_bad == 2
    assert "corrupt" in err_bad.lower()

    # Simulated Python 3.14 compression.zstd.ZstdError from zipfile.read() -> InputError (exit 2)
    class FakeZstdError(Exception):
        pass

    fake_pkg = types.ModuleType("compression")
    fake_zstd = types.ModuleType("compression.zstd")
    fake_zstd.ZstdError = FakeZstdError  # type: ignore[attr-defined]

    def _boom(_raw: bytes) -> bytes:
        raise FakeZstdError("corrupt frame")

    fake_zstd.decompress = _boom  # type: ignore[attr-defined]
    fake_pkg.zstd = fake_zstd  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "compression", fake_pkg)
    monkeypatch.setitem(sys.modules, "compression.zstd", fake_zstd)

    def _fake_read(self, info, pwd=None):
        raise FakeZstdError("native 3.14 zstd decode failed")

    monkeypatch.setattr(zipfile.ZipFile, "read", _fake_read)
    rc_314 = main(["compare", str(bad_zstd), str(bad_zstd), "--format", "inspect"])
    err_314 = capsys.readouterr().err
    assert rc_314 == 2
    assert "native 3.14 zstd decode failed" in err_314
    assert "corrupt header.json" not in err_314

    # Simulated missing zstandard on Python < 3.14 -> exit 2, points to --log-format json,
    # and does NOT mislead with a "corrupt header.json" prefix
    monkeypatch.undo()
    valid_zstd = _write_raw_zip(
        tmp_path / "valid_zstd.eval",
        [("header.json", b'{"status":"success"}', 93, None)],
    )
    monkeypatch.setitem(sys.modules, "compression", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "compression.zstd", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "zstandard", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "backports.zstd", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "pyzstd", None)  # type: ignore[arg-type]
    monkeypatch.setattr(
        zipfile.ZipFile,
        "read",
        lambda self, info, pwd=None: (_ for _ in ()).throw(NotImplementedError("method 93")),
    )
    rc_miss = main(["compare", str(valid_zstd), str(valid_zstd), "--format", "inspect"])
    err_miss = capsys.readouterr().err
    assert rc_miss == 2
    assert "--log-format json" in err_miss
    assert "corrupt header.json" not in err_miss


# ---------------------------------------------------------------------------
# 2. promptfoo --repeat task grouping (no silent n inflation)
# ---------------------------------------------------------------------------


def _make_promptfoo_repeat_rows(n_tasks: int, repeats: int, score_fn, *, reverse: bool = False):
    rows = []
    idx = 0
    task_indices = list(reversed(range(n_tasks))) if reverse else list(range(n_tasks))
    for i in task_indices:
        for r in range(repeats):
            rows.append(
                {
                    "id": f"uuid-{i}-{r}",
                    "testIdx": idx,
                    "promptIdx": 0,
                    "provider": {"id": "openai:gpt-4o-mini"},
                    "vars": {"question": f"What is {i} + {i}?"},
                    "testCase": {
                        "description": f"add-{i}",
                        "vars": {"question": f"What is {i} + {i}?"},
                        "assert": [{"type": "contains", "value": str(i + i)}],
                    },
                    "score": score_fn(i, r),
                    "success": bool(score_fn(i, r)),
                    "cost": 0.002,
                    "latencyMs": 300.0,
                }
            )
            idx += 1
    return rows


def test_promptfoo_repeat_json_and_jsonl_group_by_task_not_testidx(tmp_path: Path):
    base_rows = _make_promptfoo_repeat_rows(10, 3, lambda i, r: 0.0)
    # Candidate reverses test order to verify order-independent pairing
    cand_rows = _make_promptfoo_repeat_rows(10, 3, lambda i, r: 1.0, reverse=True)

    # Native JSON with config.evaluateOptions.repeat = 3 and distinct testIdx 0..29
    base_json = tmp_path / "base.json"
    cand_json = tmp_path / "cand.json"
    base_json.write_text(
        json.dumps({"evalId": "e-base", "config": {"evaluateOptions": {"repeat": 3}}, "results": {"results": base_rows}}),
        encoding="utf-8",
    )
    cand_json.write_text(
        json.dumps({"evalId": "e-cand", "config": {"evaluateOptions": {"repeat": 3}}, "results": {"results": cand_rows}}),
        encoding="utf-8",
    )

    loaded_base = load_eval_run(base_json)
    assert len(loaded_base) == 10
    assert all(len(s.trials) == 3 for s in loaded_base.values())

    d = compare_runs(base_json, cand_json)
    assert d.verdict == Verdict.COMMIT
    assert d.detail["region_n"] == 10
    assert d.detail["trials"]["total_trials"] == 30
    assert d.detail["trials"]["pass_at_k"]["k"] == 3
    assert d.detail["trials"]["pass_at_k"]["cand"] == pytest.approx(1.0)
    assert d.detail["trials"]["pass_at_k"]["base"] == pytest.approx(0.0)

    # JSONL WITH repeat evidence (repeatIndex or testCase.options.repeat) groups repeats cleanly
    base_jl = tmp_path / "base.jsonl"
    cand_jl = tmp_path / "cand.jsonl"
    base_rows_ridx = [{**r, "repeatIndex": idx % 3} for idx, r in enumerate(base_rows)]
    cand_rows_ridx = [{**r, "repeatIndex": idx % 3} for idx, r in enumerate(cand_rows)]
    base_jl.write_text("\n".join(json.dumps(r) for r in base_rows_ridx) + "\n", encoding="utf-8")
    cand_jl.write_text("\n".join(json.dumps(r) for r in cand_rows_ridx) + "\n", encoding="utf-8")
    d_jl = compare_runs(base_jl, cand_jl, fmt="promptfoo")
    assert d_jl.verdict == Verdict.COMMIT
    assert d_jl.detail["region_n"] == 10
    assert d_jl.detail["trials"]["total_trials"] == 30

    # JSONL with explicit metadata.id groups repeats even without repeatIndex / options.repeat
    base_rows_id = [
        {**r, "testCase": {**r["testCase"], "metadata": {"id": r["testCase"]["description"]}}}
        for r in base_rows
    ]
    cand_rows_id = [
        {**r, "testCase": {**r["testCase"], "metadata": {"id": r["testCase"]["description"]}}}
        for r in cand_rows
    ]
    base_jl_id = tmp_path / "base_id.jsonl"
    cand_jl_id = tmp_path / "cand_id.jsonl"
    base_jl_id.write_text("\n".join(json.dumps(r) for r in base_rows_id) + "\n", encoding="utf-8")
    cand_jl_id.write_text("\n".join(json.dumps(r) for r in cand_rows_id) + "\n", encoding="utf-8")
    d_jl_id = compare_runs(base_jl_id, cand_jl_id, fmt="promptfoo")
    assert d_jl_id.verdict == Verdict.COMMIT
    assert d_jl_id.detail["region_n"] == 10
    assert d_jl_id.detail["trials"]["total_trials"] == 30

    # Matrix file with two prompts under --repeat still refused cleanly
    matrix_rows = base_rows[:6] + [{**r, "promptIdx": 1} for r in base_rows[:6]]
    mat = tmp_path / "matrix.json"
    mat.write_text(
        json.dumps({"evalId": "e-mat", "config": {"evaluateOptions": {"repeat": 3}}, "results": {"results": matrix_rows}}),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="one prompt/provider per file"):
        load_eval_run(mat)


def test_promptfoo_distinct_options_not_merged_and_ambiguous_repeat_refused(tmp_path: Path):
    # Two tests per question differing ONLY in testCase.options.prefix (10ms vs 600ms).
    # Merging them would average latency to 305ms and falsely pass a 400ms p95 cap.
    def make_rows(*, repeats: int = 1):
        rows = []
        idx = 0
        for q in range(8):
            for prefix, lat in (("Brief: ", 10.0), ("Detailed: ", 600.0)):
                for _ in range(repeats):
                    rows.append(
                        {
                            "testIdx": idx,
                            "promptIdx": 0,
                            "provider": {"id": "openai:gpt-4o-mini"},
                            "vars": {"question": f"q{q}"},
                            "testCase": {
                                "vars": {"question": f"q{q}"},
                                "options": {"prefix": prefix},
                            },
                            "score": 1.0,
                            "success": True,
                            "latencyMs": lat,
                        }
                    )
                    idx += 1
        return rows

    base_p = tmp_path / "opt_base.json"
    cand_p = tmp_path / "opt_cand.json"
    base_p.write_text(json.dumps({"evalId": "b", "results": {"results": make_rows()}}), encoding="utf-8")
    cand_p.write_text(json.dumps({"evalId": "c", "results": {"results": make_rows()}}), encoding="utf-8")

    loaded = load_eval_run(cand_p)
    assert len(loaded) == 16
    assert all(not s.trials for s in loaded.values())

    dec = compare_runs(base_p, cand_p, guardrails=Guardrails(max_p95_latency_ms=400.0))
    assert dec.verdict == Verdict.REJECT
    assert dec.detail["region_n"] == 16

    # Same distinct options with --repeat 3 -> 16 tasks x 3 trials (never 8 tasks x 6 trials)
    rep_p = tmp_path / "opt_rep.json"
    rep_p.write_text(
        json.dumps(
            {
                "evalId": "r",
                "config": {"evaluateOptions": {"repeat": 3}},
                "results": {"results": make_rows(repeats=3)},
            }
        ),
        encoding="utf-8",
    )
    loaded_rep = load_eval_run(rep_p)
    assert len(loaded_rep) == 16
    assert all(len(s.trials) == 3 for s in loaded_rep.values())

    # Explicitly repeat=1 must not merge even identical testCase rows across distinct testIdx
    dup_no_rep = tmp_path / "explicit_rep1.json"
    dup_rows = [
        {"testIdx": 0, "promptIdx": 0, "vars": {"q": "same"}, "testCase": {"vars": {"q": "same"}}, "score": 1.0},
        {"testIdx": 1, "promptIdx": 0, "vars": {"q": "same"}, "testCase": {"vars": {"q": "same"}}, "score": 0.0},
    ]
    dup_no_rep.write_text(
        json.dumps({"evalId": "e1", "runtimeOptions": {"repeat": 1}, "results": {"results": dup_rows}}),
        encoding="utf-8",
    )
    assert set(load_eval_run(dup_no_rep)) == {"test-0", "test-1"}

    # Ambiguous repeat export (6 identical rows for repeat=3, no metadata.id) fails closed
    ambig = tmp_path / "ambig_rep.json"
    ambig_rows = [
        {"testIdx": i, "promptIdx": 0, "vars": {"q": "same"}, "testCase": {"vars": {"q": "same"}}, "score": 1.0}
        for i in range(6)
    ]
    ambig.write_text(
        json.dumps({"evalId": "ea", "runtimeOptions": {"repeat": 3}, "results": {"results": ambig_rows}}),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="ambiguous repeated promptfoo test case"):
        load_eval_run(ambig)


def test_promptfoo_identical_tests_json_and_jsonl_never_merge_without_repeat_evidence(tmp_path: Path):
    # Repro: two identically configured tests per question (10ms vs 600ms, 400ms p95 cap).
    # Without repeat metadata, BOTH JSON and JSONL must preserve distinct testIdx as distinct tasks.
    identical_pair = [
        {"testIdx": 0, "promptIdx": 0, "vars": {"q": "same"}, "testCase": {"vars": {"q": "same"}}, "score": 1.0, "latencyMs": 10.0},
        {"testIdx": 1, "promptIdx": 0, "vars": {"q": "same"}, "testCase": {"vars": {"q": "same"}}, "score": 1.0, "latencyMs": 600.0},
    ]
    p_json = tmp_path / "ident.json"
    p_jsonl = tmp_path / "ident.jsonl"
    p_json.write_text(json.dumps({"evalId": "e0", "results": {"results": identical_pair}}), encoding="utf-8")
    p_jsonl.write_text("\n".join(json.dumps(r) for r in identical_pair) + "\n", encoding="utf-8")
    assert set(load_eval_run(p_json)) == {"test-0", "test-1"}
    assert set(load_eval_run(p_jsonl, fmt="promptfoo")) == {"test-0", "test-1"}

    # Constant repeatIndex=0 across a non-repeated JSONL also keeps distinct testIdx separate
    p_r0 = tmp_path / "ident_r0.jsonl"
    p_r0.write_text(
        "\n".join(json.dumps({**r, "repeatIndex": 0}) for r in identical_pair) + "\n",
        encoding="utf-8",
    )
    assert set(load_eval_run(p_r0, fmt="promptfoo")) == {"test-0", "test-1"}

    # 8 questions x 2 identical tests (10ms vs 600ms), base=0 -> cand=1, 400ms p95 cap:
    # must REJECT (n=16, p95=600ms) for BOTH JSON and JSONL — never merge into n=8 at 305ms!
    def make_latency_rows(score: float):
        rows = []
        idx = 0
        for q in range(8):
            for lat in (10.0, 600.0):
                rows.append(
                    {
                        "testIdx": idx,
                        "promptIdx": 0,
                        "provider": {"id": "openai:gpt-4o-mini"},
                        "vars": {"question": f"q{q}"},
                        "testCase": {"vars": {"question": f"q{q}"}},
                        "score": score,
                        "success": bool(score),
                        "latencyMs": lat,
                    }
                )
                idx += 1
        return rows

    for ext in ("json", "jsonl"):
        b_path = tmp_path / f"lat_base.{ext}"
        c_path = tmp_path / f"lat_cand.{ext}"
        b_rows = make_latency_rows(0.0)
        c_rows = make_latency_rows(1.0)
        if ext == "json":
            b_path.write_text(json.dumps({"evalId": "lb", "results": {"results": b_rows}}), encoding="utf-8")
            c_path.write_text(json.dumps({"evalId": "lc", "results": {"results": c_rows}}), encoding="utf-8")
        else:
            b_path.write_text("\n".join(json.dumps(r) for r in b_rows) + "\n", encoding="utf-8")
            c_path.write_text("\n".join(json.dumps(r) for r in c_rows) + "\n", encoding="utf-8")
        dec = compare_runs(
            b_path,
            c_path,
            fmt="promptfoo",
            guardrails=Guardrails(max_p95_latency_ms=400.0),
        )
        assert dec.verdict == Verdict.REJECT
        assert dec.detail["region_n"] == 16
        assert dec.detail["guardrails"]["metrics"]["p95_latency_ms"]["cand_p95"] == pytest.approx(600.0)

    # With --repeat 3 and two identical configured tests (no metadata.id):
    # JSON (evaluateOptions.repeat=3), JSONL (options.repeat=3), and JSONL (repeatIndex=0,1,2)
    # must ALL reject as ambiguous rather than silently merging into 1 task with 6 trials.
    rep6_opts = [
        {
            "testIdx": i,
            "promptIdx": 0,
            "vars": {"q": "same"},
            "testCase": {"vars": {"q": "same"}, "options": {"repeat": 3}},
            "score": 1.0,
        }
        for i in range(6)
    ]
    ambig_jl_opts = tmp_path / "ambig_opts.jsonl"
    ambig_jl_opts.write_text("\n".join(json.dumps(r) for r in rep6_opts) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match="ambiguous repeated promptfoo test case"):
        load_eval_run(ambig_jl_opts, fmt="promptfoo")

    rep6_ridx = [
        {
            "testIdx": i,
            "promptIdx": 0,
            "repeatIndex": i % 3,
            "vars": {"q": "same"},
            "testCase": {"vars": {"q": "same"}},
            "score": 1.0,
        }
        for i in range(6)
    ]
    ambig_jl_ridx = tmp_path / "ambig_ridx.jsonl"
    ambig_jl_ridx.write_text("\n".join(json.dumps(r) for r in rep6_ridx) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match="ambiguous repeated promptfoo test case"):
        load_eval_run(ambig_jl_ridx, fmt="promptfoo")

    # Bare JSONL (no repeat metadata at all) with 6 identical rows keeps 6 distinct tasks
    # (never merges silently into 1 task with 6 trials)
    rep6_bare = [
        {"testIdx": i, "promptIdx": 0, "vars": {"q": "same"}, "testCase": {"vars": {"q": "same"}}, "score": 1.0}
        for i in range(6)
    ]
    bare_jl = tmp_path / "bare6.jsonl"
    bare_jl.write_text("\n".join(json.dumps(r) for r in rep6_bare) + "\n", encoding="utf-8")
    assert len(load_eval_run(bare_jl, fmt="promptfoo")) == 6


def test_promptfoo_repeat_empty_testcase_falls_back_to_stride(tmp_path: Path, capsys):
    rows = [{"testIdx": i, "promptIdx": 0, "score": 1.0 if i % 3 == 0 else 0.0} for i in range(6)]
    p = tmp_path / "bare_repeat.json"
    p.write_text(
        json.dumps({"evalId": "e1", "runtimeOptions": {"repeat": 3}, "results": {"results": rows}}),
        encoding="utf-8",
    )
    loaded = load_eval_run(p)
    assert set(loaded) == {"test-0", "test-1"}
    assert loaded["test-0"].trials == (1.0, 0.0, 0.0)
    assert loaded["test-1"].trials == (1.0, 0.0, 0.0)

    # promptfoo 0.128.0 repro: vars={} with --repeat 10.
    # JSON (top-level repeat=10) loads 1 task with 10 trials;
    # JSONL (repeatIndex=0..9, empty vars, no metadata.id) MUST fail closed (exit 2)
    # instead of inflating to 10 independent tasks and false-committing at p=0.00195.
    base_10 = [
        {"testIdx": i, "promptIdx": 0, "repeatIndex": i, "vars": {}, "testCase": {"vars": {}}, "score": 0.0}
        for i in range(10)
    ]
    cand_10 = [
        {"testIdx": i, "promptIdx": 0, "repeatIndex": i, "vars": {}, "testCase": {"vars": {}}, "score": 1.0}
        for i in range(10)
    ]
    p10_json = tmp_path / "empty_vars_rep10.json"
    p10_json.write_text(
        json.dumps({"evalId": "e10", "config": {"evaluateOptions": {"repeat": 10}}, "results": {"results": cand_10}}),
        encoding="utf-8",
    )
    loaded_10 = load_eval_run(p10_json)
    assert set(loaded_10) == {"test-0"}
    assert len(loaded_10["test-0"].trials) == 10

    b10_jl = tmp_path / "empty_vars_base.jsonl"
    c10_jl = tmp_path / "empty_vars_cand.jsonl"
    b10_jl.write_text("\n".join(json.dumps(r) for r in base_10) + "\n", encoding="utf-8")
    c10_jl.write_text("\n".join(json.dumps(r) for r in cand_10) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match="metadata\\.id"):
        load_eval_run(c10_jl, fmt="promptfoo")
    rc = main(["compare", str(b10_jl), str(c10_jl), "--format", "promptfoo"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "metadata.id" in err

    # With explicit metadata.id, JSONL empty-vars --repeat 10 loads cleanly as 1 task x 10 trials
    cand_10_id = [
        {**r, "testCase": {"vars": {}, "metadata": {"id": "single-case"}}}
        for r in cand_10
    ]
    c10_id_jl = tmp_path / "empty_vars_id.jsonl"
    c10_id_jl.write_text("\n".join(json.dumps(r) for r in cand_10_id) + "\n", encoding="utf-8")
    loaded_id = load_eval_run(c10_id_jl, fmt="promptfoo")
    assert set(loaded_id) == {"single-case"}
    assert len(loaded_id["single-case"].trials) == 10


# ---------------------------------------------------------------------------
# 3. Per-trial telemetry completeness (fail closed on partial-trial telemetry)
# ---------------------------------------------------------------------------


def test_partial_trial_telemetry_fails_closed_across_adapters(tmp_path: Path):
    # Inspect: epoch 1 has cost_usd, epochs 2 & 3 omit it -> cost_usd must be None
    def make_inspect(p: Path, complete: bool) -> Path:
        samples = []
        for i in range(8):
            for ep in (1, 2, 3):
                meta = {"cost_usd": 0.01} if (complete or ep == 1) else {}
                samples.append({"id": f"t{i}", "epoch": ep, "scores": {"acc": {"value": 1.0}}, "metadata": meta})
        p.write_text(
            json.dumps({"version": 2, "status": "success", "samples": samples}),
            encoding="utf-8",
        )
        return p

    insp_partial = make_inspect(tmp_path / "insp_partial.json", complete=False)
    insp_full = make_inspect(tmp_path / "insp_full.json", complete=True)
    assert load_eval_run(insp_partial)["t0"].cost_usd is None
    assert load_eval_run(insp_full)["t0"].cost_usd == pytest.approx(0.01)
    with pytest.raises(InputError, match="incomplete guardrail telemetry"):
        compare_runs(insp_partial, insp_full, guardrails=Guardrails(max_cost_usd=0.05))

    # promptfoo: only 1 of 3 repeats has latencyMs -> latency_ms must be None
    pf_rows = []
    for i in range(8):
        for r in range(3):
            row = {
                "testIdx": i * 3 + r,
                "promptIdx": 0,
                "testCase": {"metadata": {"id": f"t{i}"}},
                "score": 1.0,
            }
            if r == 0:
                row["latencyMs"] = 100.0
            pf_rows.append(row)
    pf_partial = tmp_path / "pf_partial.json"
    pf_partial.write_text(json.dumps({"evalId": "e", "results": {"results": pf_rows}}), encoding="utf-8")
    assert load_eval_run(pf_partial)["t0"].latency_ms is None

    # Harbor job dir: 2 of 3 trials have cost_usd -> cost_usd must be None
    hb = tmp_path / "hb_job"
    hb.mkdir()
    for t_idx in range(3):
        tdir = hb / f"task-a__tr{t_idx:04d}"
        tdir.mkdir()
        body: dict = {
            "task_name": "task-a",
            "verifier_result": {"rewards": {"reward": 1.0}},
        }
        if t_idx < 2:
            body["cost_usd"] = 0.05
        (tdir / "result.json").write_text(json.dumps(body), encoding="utf-8")
    assert load_eval_run(hb, fmt="harbor")["task-a"].cost_usd is None


# ---------------------------------------------------------------------------
# 4. Non-inferiority feasibility hint on ABSTAIN
# ---------------------------------------------------------------------------


def test_ni_feasibility_math_and_abstain_reporting(tmp_path: Path, capsys):
    f24 = non_inferiority_feasibility(24, 0.03, binary=False, alpha=0.05)
    assert f24["method"] == "empirical_bernstein"
    assert f24["zero_diff_feasible"] is False
    assert f24["min_margin_at_n"] == pytest.approx(0.889107, abs=1e-4)
    assert f24["min_n_for_margin"] == 683

    f50 = non_inferiority_feasibility(50, 0.03, binary=False, alpha=0.05)
    assert f50["min_margin_at_n"] == pytest.approx(0.417336, abs=1e-4)

    fb24 = non_inferiority_feasibility(24, 0.03, binary=True, alpha=0.05)
    assert fb24["method"] == "binary_exact"
    assert fb24["zero_diff_feasible"] is False
    assert fb24["min_margin_at_n"] == pytest.approx(0.14247, abs=1e-4)
    assert fb24["min_n_for_margin"] == 122

    # non_inferiority_needed must honor empirical Bernstein floor (>= 683 - 24 = 659)
    m_zero = eval_pair_trials(list(range(24)), lambda _: ([1.0, 0.0, 1.0], [1.0, 0.0, 1.0]))
    assert non_inferiority_needed(m_zero, 0.03, alpha=0.05) == 659

    # CLI & Markdown rendering on an n=24, k=3 multi-trial NI ABSTAIN
    base = tmp_path / "b.jsonl"
    cand = tmp_path / "c.jsonl"
    base.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "trials": [1, 0, 1]}) for i in range(24)) + "\n",
        encoding="utf-8",
    )
    cand.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "trials": [1, 0, 1]}) for i in range(24)) + "\n",
        encoding="utf-8",
    )
    rc = main(["compare", str(base), str(cand), "--mode", "non-inferior", "--margin", "0.03"])
    out = capsys.readouterr().out
    assert rc == 3
    assert "infeasible margin: empirical_bernstein cannot certify margin 0.03 at n=24" in out
    assert "0.8891" in out
    assert "n >= 683" in out

    dec = compare_runs(base, cand, mode="non_inferior", margin=0.03)
    assert dec.detail["ni_feasibility"]["min_n_for_margin"] == 683
    md = format_markdown(dec)
    assert "infeasible under `empirical_bernstein`" in md
    assert "0.8891" in md
    assert "683" in md


    # Near-zero margin (where 1.0 - margin == 1.0 in float64) must terminate immediately
    f_tiny_bin = non_inferiority_feasibility(8, 1e-17, binary=True, alpha=0.05)
    assert f_tiny_bin["zero_diff_feasible"] is False
    assert f_tiny_bin["min_n_for_margin"] > 10**17

    f_tiny_eb = non_inferiority_feasibility(8, 1e-17, binary=False, alpha=0.05)
    assert f_tiny_eb["zero_diff_feasible"] is False
    assert f_tiny_eb["min_n_for_margin"] > 10**17

    # Extreme subnormal margins (1e-310) never report bogus min_n=1/2 or raise OverflowError
    f_sub_bin = non_inferiority_feasibility(8, 1e-310, binary=True, alpha=0.05)
    assert f_sub_bin["zero_diff_feasible"] is False
    assert f_sub_bin["min_n_for_margin"] is None

    f_sub_eb = non_inferiority_feasibility(8, 1e-310, binary=False, alpha=0.05)
    assert f_sub_eb["zero_diff_feasible"] is False
    assert f_sub_eb["min_n_for_margin"] is None

    m_bin_8 = eval_pair(list(range(8)), lambda _: (1.0, 1.0))
    m_bin_var = eval_pair(list(range(8)), lambda i: (1.0, 0.0) if i == 0 else (1.0, 1.0))
    m_2tr_8 = eval_pair_trials(list(range(8)), lambda _: ([1.0, 0.0], [1.0, 0.0]))
    assert non_inferiority_needed(m_bin_8, 1e-310, alpha=0.05) == 0
    assert non_inferiority_needed(m_bin_var, 1e-310, alpha=0.05) == 0
    assert non_inferiority_needed(m_2tr_8, 1e-310, alpha=0.05) == 0
    assert non_inferiority_needed(m_bin_8, 1e-17, alpha=0.05) > 10**17
    assert tasks_needed(1e-155, base=0.5) == 0
    assert tasks_needed(1e-200, base=0.5) == 0

    # gateadapt power rejects sub-floor / unestimable effects up front (exit 2, never "0 / sufficient")
    for bad_power_argv in (
        ["power", "--effect", "1e-155", "--base", "0.5"],
        ["power", "--effect", "0", "--base", "0.5"],
        ["power", "--effect", "0.1", "--base", "1.0"],
    ):
        rc_p = main(bad_power_argv)
        err_p = capsys.readouterr().err
        assert rc_p == 2
        assert err_p

    # Exact equality boundary: (1 - 0.5)^2 == 0.25 == alpha / 2 (not <), so min_n must be 3
    f_eq = non_inferiority_feasibility(2, 0.5, binary=True, alpha=0.5)
    assert f_eq["min_n_for_margin"] == 3
    assert f_eq["zero_diff_feasible"] is False

    # Gate validates margin >= 1e-9 up front (exit 2) and abstains promptly at the 1e-9 boundary
    tiny_base = {f"t{i}": 1.0 for i in range(8)}
    tiny_cand = {f"t{i}": 1.0 for i in range(8)}
    for bad_margin in (1e-310, 1e-17, float("nan"), float("inf")):
        with pytest.raises(InputError, match="non-inferiority margin"):
            compare_runs(tiny_base, tiny_cand, mode="non_inferior", margin=bad_margin)
    rc_bad_m = main(["compare", str(base), str(cand), "--mode", "non-inferior", "--margin", "1e-310"])
    err_bad_m = capsys.readouterr().err
    assert rc_bad_m == 2
    assert "non-inferiority margin" in err_bad_m

    dec_floor = compare_runs(tiny_base, tiny_cand, mode="non_inferior", margin=1e-9)
    assert dec_floor.verdict == Verdict.ABSTAIN_WITH_RECORD
    assert dec_floor.detail["needed"]["need"] > 10**9
    assert dec_floor.detail["ni_feasibility"]["min_n_for_margin"] > 10**9


# ---------------------------------------------------------------------------
# 5. GitHub Action pass-k input forwarding
# ---------------------------------------------------------------------------


def test_github_action_pass_k_input(tmp_path: Path):
    action_path = ROOT / "action.yml"
    if not action_path.is_file():
        pytest.skip("action.yml not present outside repo root")
    action_text = action_path.read_text(encoding="utf-8")
    action = yaml.safe_load(action_text)
    assert "pass-k" in action["inputs"]
    assert "[1e-9, 1)" in action["inputs"]["margin"]["description"]

    m = re.search(r"python3 - <<'PY'\n(.*?)\n\s+PY", action_text, re.DOTALL)
    assert m is not None
    py_code = textwrap.dedent(m.group(1))

    base = tmp_path / "base.jsonl"
    cand = tmp_path / "cand.jsonl"
    base.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "trials": [0, 0, 0]}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    cand.write_text(
        "\n".join(json.dumps({"id": f"t{i}", "trials": [1, 1, 0]}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    gh_out = tmp_path / "gh_out.txt"
    gh_sum = tmp_path / "gh_sum.md"
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        GITHUB_OUTPUT=str(gh_out),
        GITHUB_STEP_SUMMARY=str(gh_sum),
        GA_MODE="compare",
        GA_BASELINE=str(base),
        GA_CANDIDATE=str(cand),
        GA_PASS_K="2",
    )
    proc = subprocess.run(
        [sys.executable, "-c", py_code],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    summary_md = gh_sum.read_text(encoding="utf-8")
    assert "pass@2" in summary_md
    assert "pass^2" in summary_md
