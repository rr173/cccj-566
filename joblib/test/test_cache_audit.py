"""Tests for the read-only cache audit and optional repair entry point."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from joblib import Memory
from joblib.cache_audit import (
    AUDIT_SCHEMA,
    CORRUPT,
    HEALTHY,
    MISSING_COMPANIONS,
    UNDETERMINED,
    CacheAuditError,
    CacheAuditReport,
    ReportLoadError,
    _run_worker,
    audit_cache,
    load_audit_report,
    load_repair_index,
)

pytest.importorskip("numpy")


def _make_cached_function(memory, name="audit_func", payload_size=0):
    def func(x, payload=None):
        result = {"x": x, "nested": [1, 2, {"a": x}]}
        if payload_size:
            result["payload"] = np.arange(payload_size)
        return result

    func.__name__ = name
    return memory.cache(func)


def _cache_files(root, name="output.pkl"):
    found = []
    for dirpath, _, filenames in os.walk(root):
        if name in filenames:
            found.append(os.path.join(dirpath, name))
    return sorted(found)


def _tree_digest(root):
    digest = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for filename in sorted(filenames):
            path = os.path.join(dirpath, filename)
            rel = os.path.relpath(path, root)
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            with open(path, "rb") as fh:
                while True:
                    block = fh.read(1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
    return digest.hexdigest()


@pytest.fixture(params=[False, "zlib", ("gzip", 3), ("bz2", 3), ("xz", 3)])
def compressed_memory(request, tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress=request.param, verbose=0)
    yield memory, location
    if hasattr(memory, "clear"):
        memory.clear(warn=False)


def test_audit_reports_healthy_entry_with_ranges(compressed_memory, tmp_path):
    memory, location = compressed_memory
    cached = _make_cached_function(memory, payload_size=64)
    result = cached("value")
    assert result["x"] == "value"
    assert result["nested"] == [1, 2, {"a": "value"}]
    np.testing.assert_array_equal(result["payload"], np.arange(64))

    report_path = os.path.join(tmp_path, "report.json")
    report = audit_cache(str(location), report_path=report_path)

    assert report.summary[HEALTHY] == 1
    entry = report.entries[0]
    assert entry["category"] == HEALTHY
    assert entry["reason"] is None
    assert entry["verified_by_id"] is True
    assert entry["content_stable"] is True
    assert entry["value_fingerprint"]
    assert entry["compression_confirmed_from_bytes"] is True
    assert entry["magic_hex"]
    assert entry["file_byte_ranges"]["file_size"] == os.path.getsize(
        os.path.join(entry["directory"], "output.pkl")
    )
    assert entry["files"]["metadata.json"]["exists"]
    assert entry["files"]["func_code.py"]["exists"]
    assert entry["metadata_summary"]["valid_json"] is True
    assert entry["func_code_summary"]["readable"] is True

    # The report must be reopenable in a brand-new process.
    reopened = CacheAuditReport.load(report_path)
    assert reopened.summary == report.summary
    assert reopened.entries[0]["result_id"] == entry["result_id"]
    assert reopened.to_dict()["schema"] == AUDIT_SCHEMA


def test_report_reopens_in_fresh_process(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    report_path = os.path.join(tmp_path, "report.json")
    audit_cache(str(location), report_path=report_path)

    script = textwrap.dedent(
        f"""
        import json
        from joblib.cache_audit import load_audit_report
        report = load_audit_report({report_path!r})
        print(json.dumps({{"summary": report.summary,
                           "ids": report.result_ids("healthy")}}))
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.dirname(os.path.dirname(__file__)))]
        + [p for p in sys.path if p and os.path.isdir(p)]
    )
    completed = subprocess.run(
        [sys.executable, "-P", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["summary"]["healthy"] == 1
    assert len(payload["ids"]) == 1


def test_audit_survives_corrupt_neighbors(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    for value in ("keep-a", "keep-b", "broken", "keep-c"):
        cached(value)

    outputs = _cache_files(str(location))
    assert len(outputs) == 4
    # Locate the broken output through the metadata that mentions it.
    broken_path = None
    for path in outputs:
        metadata = os.path.join(os.path.dirname(path), "metadata.json")
        with open(metadata, "r", encoding="utf-8") as fh:
            if "broken" in fh.read():
                broken_path = path
                break
    assert broken_path is not None
    with open(broken_path, "rb") as fh:
        data = fh.read()
    with open(broken_path, "wb") as fh:
        fh.write(data[: len(data) // 2])

    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    assert report.summary[HEALTHY] == 3
    assert report.summary[CORRUPT] == 1
    corrupt_entry = [e for e in report.entries if e["category"] == CORRUPT][0]
    assert corrupt_entry["reason"] == "compressed_stream_truncated"
    assert corrupt_entry["file_byte_ranges"]["compressed_offset"] >= 0
    assert corrupt_entry["file_byte_ranges"]["compressed_end"] >= 0
    # The healthy neighbours still load by id.
    for entry in report.entries:
        if entry["category"] == HEALTHY:
            answer = _run_worker(
                {
                    "action": "load_by_id",
                    "location": os.path.join(str(location), "joblib"),
                    "call_id": [entry["func_id"], entry["args_id"]],
                    "expected_fingerprint": entry["value_fingerprint"],
                },
                120,
            )
            assert answer["status"] == "ok"
            assert answer["matches_expected"]


def test_unknown_magic_is_reported_with_offset(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    (output,) = _cache_files(str(location))
    with open(output, "wb") as fh:
        fh.write(b"\x00\x01not-a-known-format")

    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    assert report.summary[CORRUPT] == 1
    entry = report.entries[0]
    assert entry["reason"] == "unknown_compression_magic"
    assert entry["compression"] == "unknown"
    assert entry["file_byte_ranges"]["compressed_offset"] == 0
    assert entry["file_byte_ranges"]["compressed_end"] > 0


def test_trailing_bytes_are_not_accepted(tmp_path):
    location = tmp_path / "cache"
    for compress in (False, "zlib", ("gzip", 3), ("bz2", 3), ("xz", 3)):
        shutil.rmtree(str(location), ignore_errors=True)
        memory = Memory(location=str(location), compress=compress, verbose=0)
        cached = _make_cached_function(memory)
        cached(1)
        (output,) = _cache_files(str(location))
        with open(output, "ab") as fh:
            fh.write(b"TRAILING")
        report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
        assert report.summary[CORRUPT] == 1, compress
        entry = report.entries[0]
        assert entry["reason"] in (
            "pickle_trailing_bytes",
            "compressed_trailing_bytes",
        ), compress
        assert entry["file_byte_ranges"]["compressed_offset"] >= 0


def test_missing_metadata_is_missing_companion(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    cached(2)
    metadata_files = _cache_files(str(location), "metadata.json")
    os.unlink(metadata_files[0])

    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    assert report.summary[MISSING_COMPANIONS] == 1
    entry = [e for e in report.entries if e["category"] == MISSING_COMPANIONS][0]
    assert entry["reason"] == "missing_metadata"

    # The healthy sibling is still readable.
    healthy = [e for e in report.entries if e["category"] == HEALTHY]
    assert len(healthy) == 1


def test_invalid_metadata_is_corrupt(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    metadata_files = _cache_files(str(location), "metadata.json")
    with open(metadata_files[0], "w", encoding="utf-8") as fh:
        fh.write("{not json")

    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    assert report.summary[CORRUPT] == 1
    assert report.entries[0]["reason"] == "metadata_invalid_json"


def test_missing_func_code_is_missing_companion(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    (func_code,) = _cache_files(str(location), "func_code.py")
    os.unlink(func_code)
    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    assert report.summary[MISSING_COMPANIONS] == 1
    assert report.entries[0]["reason"] == "missing_func_code"


def test_checksum_failure_is_reported(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress=("gzip", 3), verbose=0)
    cached = _make_cached_function(memory, payload_size=2048)
    cached(1)
    (output,) = _cache_files(str(location))
    with open(output, "rb") as fh:
        data = bytearray(fh.read())
    data[len(data) // 2] ^= 0xFF
    with open(output, "wb") as fh:
        fh.write(data)
    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    assert report.summary[CORRUPT] == 1
    entry = report.entries[0]
    assert entry["reason"] == "decompression_checksum_failed"
    assert entry["file_byte_ranges"]["compressed_offset"] >= 0
    assert entry["diagnostic"]["exceptions"]


def test_truncated_pickle_without_compression(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress=False, verbose=0)
    cached = _make_cached_function(memory, payload_size=1024)
    cached(1)
    (output,) = _cache_files(str(location))
    with open(output, "rb") as fh:
        data = fh.read()
    with open(output, "wb") as fh:
        fh.write(data[:-10])
    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    assert report.summary[CORRUPT] == 1
    entry = report.entries[0]
    assert entry["reason"] == "pickle_truncated"
    assert entry["file_byte_ranges"]["compressed_offset"] >= 0


def test_filter_selects_by_id(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached("a")
    cached("b")
    full = audit_cache(str(location), report_path=str(tmp_path / "full.json"))
    target = full.entries[0]["result_id"]

    filtered = audit_cache(
        str(location),
        result_ids=[target],
        report_path=str(tmp_path / "filtered.json"),
    )
    assert filtered.summary["total"] == 1
    assert filtered.entries[0]["result_id"] == target

    # Filter by (func_id, args_id) tuple.
    entry = full.entries[1]
    by_tuple = audit_cache(
        str(location),
        result_ids=[(entry["func_id"], entry["args_id"])],
        report_path=str(tmp_path / "tuple.json"),
    )
    assert by_tuple.summary["total"] == 1
    assert by_tuple.entries[0]["result_id"] == entry["result_id"]

    # Wildcard.
    wildcard = audit_cache(
        str(location),
        result_ids="*",
        report_path=str(tmp_path / "wild.json"),
    )
    assert wildcard.summary["total"] == 2


def test_bad_input_does_not_poison_later_audit(tmp_path):
    bad_location = tmp_path / "bad"
    memory = Memory(location=str(bad_location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    (output,) = _cache_files(str(bad_location))
    with open(output, "wb") as fh:
        fh.write(b"garbage")
    bad_report = audit_cache(str(bad_location), report_path=str(tmp_path / "bad.json"))
    assert bad_report.summary[CORRUPT] == 1

    good_location = tmp_path / "good"
    memory = Memory(location=str(good_location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    good_report = audit_cache(str(good_location), report_path=str(tmp_path / "good.json"))
    assert good_report.summary[HEALTHY] == 1


def test_repair_only_copies_healthy_and_keeps_original(tmp_path):
    location = tmp_path / "cache"
    for compress, value in [
        (False, 0),
        ("zlib", 1),
        (("gzip", 3), 2),
        (("bz2", 3), 3),
        (("xz", 3), 4),
    ]:
        memory = Memory(location=str(location), compress=compress, verbose=0)
        cached = _make_cached_function(memory, payload_size=32)
        cached(value)
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory, payload_size=32)
    for value in (5, 6, 7):
        cached(value)

    outputs = _cache_files(str(location))
    assert len(outputs) == 8
    # Corrupt two results in different positions: one truncated, one with a
    # bad checksum in the middle.
    with open(outputs[2], "rb") as fh:
        data = fh.read()
    with open(outputs[2], "wb") as fh:
        fh.write(data[: max(len(data) // 2, 1)])
    with open(outputs[5], "rb") as fh:
        data = bytearray(fh.read())
    data[len(data) // 2] ^= 0xFF
    with open(outputs[5], "wb") as fh:
        fh.write(data)

    before = _tree_digest(str(location))
    report_path = os.path.join(tmp_path, "report.json")
    repaired_root = os.path.join(tmp_path, "repaired")
    report = audit_cache(
        str(location),
        report_path=report_path,
        repair_to=repaired_root,
    )
    assert report.summary[HEALTHY] == 6
    assert report.summary[CORRUPT] == 2
    assert _tree_digest(str(location)) == before, "original cache was modified"

    repair = report.repair
    assert repair["status"] == "published"
    assert len(repair["copied_result_ids"]) == 6
    assert sorted(repair["skipped_result_ids"]) == sorted(
        report.result_ids(CORRUPT)
    )

    index = load_repair_index(repair["index_path"])
    assert len(index["entries"]) == 6
    assert sorted(entry["result_id"] for entry in index["entries"]) == sorted(
        report.result_ids(HEALTHY)
    )
    for entry in index["entries"]:
        assert entry["result_id"] not in repair["skipped_result_ids"]

    # Fresh process reads every repaired value by its original id.
    repaired_location = os.path.join(repaired_root, "joblib")
    for entry in index["entries"]:
        answer = _run_worker(
            {
                "action": "load_by_id",
                "location": repaired_location,
                "call_id": [entry["func_id"], entry["args_id"]],
                "expected_fingerprint": entry["value_fingerprint"],
            },
            120,
        )
        assert answer["status"] == "ok", answer
        assert answer["matches_expected"] is True

    # Corrupt outputs are not present in the repaired cache.
    for corrupt_id in report.result_ids(CORRUPT):
        entry = report.entry(corrupt_id)
        assert not os.path.exists(
            os.path.join(
                repaired_location, *entry["relative_path"].split("/"), "output.pkl"
            )
        )


def test_repair_refuses_existing_destination(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    destination = tmp_path / "repaired"
    destination.mkdir()
    with pytest.raises(CacheAuditError):
        audit_cache(
            str(location),
            report_path=str(tmp_path / "r.json"),
            repair_to=str(destination),
        )
    assert os.listdir(str(destination)) == []


def test_repair_failure_leaves_no_partial_cache(tmp_path, monkeypatch):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    for value in (1, 2, 3):
        cached(value)
    destination = tmp_path / "repaired"

    from joblib import cache_audit

    real_worker = cache_audit._run_worker

    calls = {"count": 0}

    def flaky_worker(request, timeout, python=None):
        if request.get("action") == "load_by_id" and "repaired" in request.get(
            "location", ""
        ):
            calls["count"] += 1
            if calls["count"] >= 2:
                return {"status": "error", "reason": "id_load_failed"}
        return real_worker(request, timeout, python)

    monkeypatch.setattr(cache_audit, "_run_worker", flaky_worker)
    with pytest.raises(cache_audit.CacheRepairError):
        audit_cache(
            str(location),
            report_path=str(tmp_path / "r.json"),
            repair_to=str(destination),
        )
    assert not os.path.exists(str(destination))
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith("repaired")]
    assert leftovers == ["repaired.index.json"] or leftovers == []
    for leftover in leftovers:
        assert not os.path.exists(os.path.join(tmp_path, leftover))


def test_report_load_rejects_foreign_json(tmp_path):
    path = tmp_path / "foreign.json"
    path.write_text(json.dumps({"hello": "world"}))
    with pytest.raises(ReportLoadError):
        load_audit_report(str(path))


def test_in_progress_directory_is_undetermined(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    func_dir = os.path.dirname(_cache_files(str(location))[0])
    func_dir = os.path.dirname(func_dir)
    os.makedirs(os.path.join(func_dir, "abc", "0" * 29))
    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    assert report.summary[UNDETERMINED] == 1
    assert report.result_ids(UNDETERMINED)[0].endswith("abc" + "0" * 29)


def test_audit_during_concurrent_writes(tmp_path):
    import threading

    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress=("gzip", 3), verbose=0)
    cached = _make_cached_function(memory, payload_size=16)
    for value in range(4):
        cached(value)

    errors = []

    def writer():
        other = Memory(location=str(location), compress=("gzip", 3), verbose=0)
        other_cached = _make_cached_function(other, payload_size=16)
        for value in range(4, 24):
            try:
                other_cached(value)
            except Exception as exc:  # pragma: no cover - diagnostic
                errors.append(exc)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        while thread.is_alive():
            report = audit_cache(
                str(location), report_path=str(tmp_path / "r.json")
            )
            for entry in report.entries:
                if entry["category"] == HEALTHY:
                    assert entry["verified_by_id"] is True
                    assert entry["content_stable"] is True
    finally:
        thread.join()
    assert errors == []

    final = audit_cache(str(location), report_path=str(tmp_path / "final.json"))
    assert final.summary[HEALTHY] == final.summary["total"]
    assert final.summary[HEALTHY] >= 24


def test_duplicate_result_id_is_not_reported_twice(tmp_path):
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    (output,) = _cache_files(str(location))
    result_dir = os.path.dirname(output)
    # Recreate the legacy (unsharded) layout next to the sharded one, with a
    # complete set of companion files so it is a genuine duplicate.
    shard_dir, tail = os.path.split(result_dir)
    func_dir = os.path.dirname(shard_dir)
    legacy = os.path.join(func_dir, os.path.basename(shard_dir) + tail)
    os.makedirs(legacy)
    for name in ("output.pkl", "metadata.json"):
        shutil.copy2(os.path.join(result_dir, name), os.path.join(legacy, name))
    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    ids = [entry["result_id"] for entry in report.entries]
    assert len(ids) == len(set(ids))
    assert report.summary[UNDETERMINED] == 1
    entry = report.entries[0]
    assert entry["reason"] == "duplicate_result_id"
    assert len(entry["duplicate_paths"]) == 1


def test_end_to_end_acceptance(tmp_path):
    """Build -> damage -> audit -> repair -> fresh-process verification."""
    from joblib.test import _cache_audit_acceptance as acceptance

    work = tmp_path / "acceptance"
    work.mkdir()
    result = acceptance.main(str(work))
    assert result["original_unchanged"] is True
    assert result["summary"]["healthy"] == 6
    assert result["summary"]["corrupt"] == 2
    assert result["child"]["healthy_checked"] == 6
    assert sorted(result["child"]["corrupt"].values()) == [
        "compressed_stream_truncated",
        "decompression_checksum_failed",
    ]
    for diagnostic in result["child"]["corrupt_offsets"]:
        assert diagnostic["compressed_offset"] is not None
        assert diagnostic["compressed_end"] is not None


def test_worker_memory_stays_bounded_for_large_arrays(tmp_path):
    """A large in-memory array must not be materialized by the verifier."""
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory, payload_size=2 * 1024 * 1024)
    cached(1)
    (output,) = _cache_files(str(location))

    answer = _run_worker({"action": "verify_file", "path": output}, 300)
    assert answer["status"] == "ok"
    assert answer["value_fingerprint"]

    # Inspect a probe process that verifies the same file and reports its
    # peak RSS.  ``ru_maxrss`` is inherited across ``exec`` on Linux (the
    # accounting lives in the parent's signal struct), so read VmHWM instead,
    # which is reset when the address space is replaced.
    probe = textwrap.dedent(
        f"""
        import json, sys
        from joblib._cache_audit_worker import verify_file
        result = verify_file({output!r})
        peak_kib = 0
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    peak_kib = int(line.split()[1])
        print(json.dumps({{"status": result["status"],
                          "peak_mib": peak_kib / 1024}}))
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.dirname(os.path.dirname(__file__)))]
        + [p for p in sys.path if p and os.path.isdir(p)]
    )
    completed = subprocess.run(
        [sys.executable, "-P", "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["status"] == "ok"
    assert payload["peak_mib"] < 80, payload


def test_audit_does_not_create_store_backend_info(tmp_path):
    """The audit must be strictly read-only, including in the store root."""
    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    backend = os.path.join(str(location), "joblib")
    info = os.path.join(backend, "store_backend_info.json")
    gitignore = os.path.join(str(location), ".gitignore")
    # Simulate a cache that has neither file yet.
    os.unlink(info)
    if os.path.exists(gitignore):
        os.unlink(gitignore)
    before = _tree_digest(str(location))

    report = audit_cache(str(location), report_path=str(tmp_path / "r.json"))
    assert report.summary[HEALTHY] == 1
    assert _tree_digest(str(location)) == before
    assert not os.path.exists(info)
    assert not os.path.exists(gitignore)


def test_worker_timeout_is_undetermined(tmp_path):
    from joblib import cache_audit as audit_module

    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)
    report = audit_module.audit_cache(
        str(location), report_path=str(tmp_path / "r.json"), timeout=0.0001
    )
    # The worker either never starts or is killed while importing; either way
    # the result must not be called healthy or corrupt.
    assert report.summary[UNDETERMINED] == 1
    assert report.entries[0]["reason"] in (
        audit_module.REASON_WORKER_TIMEOUT,
        audit_module.REASON_WORKER_CRASHED,
    )


def test_worker_crash_is_undetermined(tmp_path, monkeypatch):
    from joblib import cache_audit as audit_module

    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    cached = _make_cached_function(memory)
    cached(1)

    import subprocess

    real_run = subprocess.run

    def crashing_run(*args, **kwargs):
        class Result:
            returncode = -9
            stdout = b""
            stderr = b"killed"

        return Result()

    monkeypatch.setattr(audit_module.subprocess, "run", crashing_run)
    report = audit_module.audit_cache(
        str(location), report_path=str(tmp_path / "r.json")
    )
    assert report.summary[UNDETERMINED] == 1
    assert report.entries[0]["reason"] == audit_module.REASON_WORKER_CRASHED
    monkeypatch.setattr(audit_module.subprocess, "run", real_run)


def test_repair_index_absent_after_failed_publish(tmp_path, monkeypatch):
    from joblib import cache_audit as audit_module

    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    for value in (1, 2):
        _make_cached_function(memory)(value)
    destination = tmp_path / "repaired"

    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated publish failure")
        return real_replace(src, dst)

    monkeypatch.setattr(audit_module.os, "replace", flaky_replace)
    with pytest.raises(OSError):
        audit_module.audit_cache(
            str(location),
            report_path=str(tmp_path / "r.json"),
            repair_to=str(destination),
        )
    # The cache rename succeeded but the index rename did not: the cache is
    # rolled back, so no partial result is left behind.
    assert not destination.exists()
    assert not (tmp_path / "r.json").exists()
    leftovers = [
        p.name
        for p in tmp_path.iterdir()
        if "repaired" in p.name or p.name.endswith(".tmp")
    ]
    assert leftovers == []


def test_repair_rolls_back_when_report_publish_fails(tmp_path, monkeypatch):
    from joblib import cache_audit as audit_module

    location = tmp_path / "cache"
    memory = Memory(location=str(location), compress="zlib", verbose=0)
    for value in (1, 2):
        _make_cached_function(memory)(value)
    destination = tmp_path / "repaired"
    report_path = tmp_path / "r.json"

    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 3:  # cache, index, then report
            raise OSError("simulated report publish failure")
        return real_replace(src, dst)

    monkeypatch.setattr(audit_module.os, "replace", flaky_replace)
    with pytest.raises(OSError):
        audit_module.audit_cache(
            str(location),
            report_path=str(report_path),
            repair_to=str(destination),
        )
    # Everything that had been published is rolled back.
    assert not destination.exists()
    assert not report_path.exists()
    assert not (tmp_path / "repaired.index.json").exists()
    assert [p.name for p in tmp_path.iterdir() if "repaired" in p.name] == []
