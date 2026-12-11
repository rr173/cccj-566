"""End-to-end acceptance test for the cache audit and repair entry point.

This module can be executed directly.  It builds a cache with a baseline of
known values, damages two results at different positions, audits and repairs
the cache, then re-runs the checks in a *fresh* process that reopens the
report and the repaired cache and compares every healthy value with the
baseline.  It also checks that the original cache is byte-for-byte unchanged.

Run::

    python -I -m joblib.test._cache_audit_acceptance <work_dir>
"""

import hashlib
import json
import os
import subprocess
import sys
import textwrap

MIB = 1024 * 1024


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
                    block = fh.read(MIB)
                    if not block:
                        break
                    digest.update(block)
    return digest.hexdigest()


def _cache_outputs(root):
    found = []
    for dirpath, _, filenames in os.walk(root):
        if "output.pkl" in filenames:
            found.append(os.path.join(dirpath, "output.pkl"))
    return sorted(found)


def build(cache_root):
    from joblib import Memory

    import acceptance_funcs

    compressors = [False, "zlib", ("gzip", 3), ("bz2", 3), ("xz", 3), "zlib",
                   ("gzip", 3), ("bz2", 3)]
    baseline = {}
    for index, compress in enumerate(compressors):
        memory = Memory(location=cache_root, compress=compress, verbose=0)
        cached = memory.cache(acceptance_funcs.func)
        value = cached(index, index * 10)
        baseline[f"{cached.func_id}/{cached._get_args_id(index, index * 10)}"] = {
            "x": value["x"],
            "extra": value["extra"],
            "arr_sum": int(value["arr"].sum()),
            "blob_len": len(value["blob"]),
            "blob_sha": hashlib.sha256(value["blob"]).hexdigest(),
            "compression": compress if isinstance(compress, str)
            else (compress[0] if compress else "none"),
        }
    return baseline


def damage(cache_root):
    outputs = _cache_outputs(cache_root)
    assert len(outputs) == 8, outputs

    def compression_of(path):
        with open(path, "rb") as fh:
            head = fh.read(8)
        if head.startswith(b"\x1f\x8b"):
            return "gzip"
        if head.startswith(b"\xfd7zXZ\x00"):
            return "xz"
        if head.startswith(b"BZh"):
            return "bz2"
        if head[:1] == b"\x78" and (head[0] * 256 + head[1]) % 31 == 0:
            return "zlib"
        return "none"

    # Damage only compressed results: an uncompressed pickle with a flipped
    # bit is not detectable without a checksum, by design.
    compressed = [path for path in outputs if compression_of(path) != "none"]
    assert len(compressed) >= 2
    # One short compressed file: truncate it so the stream ends mid-array.
    short = min(compressed, key=os.path.getsize)
    with open(short, "rb") as fh:
        data = fh.read()
    with open(short, "wb") as fh:
        fh.write(data[: max(1, len(data) * 2 // 3)])
    # One larger compressed file: flip a bit in the middle (checksum failure).
    long = max(compressed, key=os.path.getsize)
    with open(long, "rb") as fh:
        data = bytearray(fh.read())
    data[len(data) // 2] ^= 0xFF
    with open(long, "wb") as fh:
        fh.write(data)
    return short, long


def child_check(report_path, repair_root, baseline_path):
    """Run in a fresh interpreter: reopen report and repaired cache."""
    from joblib import Memory
    from joblib.cache_audit import load_audit_report, load_repair_index

    with open(baseline_path, "r", encoding="utf-8") as fh:
        baseline = json.load(fh)
    report = load_audit_report(report_path)
    index = load_repair_index(report.repair["index_path"])

    healthy_ids = set(report.result_ids("healthy"))
    assert healthy_ids == set(entry["result_id"] for entry in index["entries"])
    assert report.summary["healthy"] == 6, report.summary
    assert report.summary["corrupt"] == 2, report.summary

    repaired_location = str(repair_root)
    memory = Memory(location=repaired_location, verbose=0)

    # Rebuild the cached functions with the same source by importing the
    # module that defines them: the acceptance test writes it next to the
    # working directory.
    import acceptance_funcs

    checks = 0
    for result_id in sorted(healthy_ids):
        expected = baseline[result_id]
        func_id, args_id = result_id.rsplit("/", 1)
        # The result id encodes the function; the acceptance fixture only
        # defines one function, so its id must match.
        cached = memory.cache(acceptance_funcs.func)
        assert f"{cached.func_id}/{cached._get_args_id(expected['x'], expected['extra'])}" == result_id
        value = cached(expected["x"], expected["extra"])
        assert value["x"] == expected["x"]
        assert value["extra"] == expected["extra"]
        assert int(value["arr"].sum()) == expected["arr_sum"]
        assert value["blob"] == bytes([expected["x"] % 251]) * expected["blob_len"]
        assert hashlib.sha256(value["blob"]).hexdigest() == expected["blob_sha"]
        checks += 1

    return {
        "healthy_checked": checks,
        "corrupt": {
            entry["result_id"]: entry["reason"]
            for entry in report.entries
            if entry["category"] == "corrupt"
        },
        "corrupt_offsets": [
            {
                "reason": entry["reason"],
                "compressed_offset": entry["file_byte_ranges"].get(
                    "compressed_offset"
                ),
                "compressed_end": entry["file_byte_ranges"].get("compressed_end"),
            }
            for entry in report.entries
            if entry["category"] == "corrupt"
        ],
        "summary": report.summary,
    }


def main(work_dir):
    sys.path.insert(0, work_dir)
    cache_root = os.path.join(work_dir, "cache")
    report_path = os.path.join(work_dir, "report.json")
    repair_root = os.path.join(work_dir, "repaired")
    baseline_path = os.path.join(work_dir, "baseline.json")
    funcs_path = os.path.join(work_dir, "acceptance_funcs.py")

    with open(funcs_path, "w", encoding="utf-8") as fh:
        fh.write(
            textwrap.dedent(
                """
                import numpy as np


                def func(x, extra):
                    return {
                        "x": x,
                        "extra": extra,
                        "arr": np.arange(x, dtype=np.int64),
                        "blob": bytes([x % 251]) * 4096,
                    }
                """
            )
        )
    import importlib

    import acceptance_funcs

    importlib.reload(acceptance_funcs)

    baseline = build(cache_root)
    with open(baseline_path, "w", encoding="utf-8") as fh:
        json.dump(baseline, fh)

    damaged = damage(cache_root)
    before = _tree_digest(cache_root)

    from joblib.cache_audit import audit_cache

    report = audit_cache(
        cache_root, report_path=report_path, repair_to=repair_root
    )
    assert _tree_digest(cache_root) == before, "audit or repair modified the original"
    assert report.summary["healthy"] == 6, report.summary
    assert report.summary["corrupt"] == 2, report.summary

    child = textwrap.dedent(
        f"""
        import json
        from joblib.test._cache_audit_acceptance import child_check
        print(json.dumps(child_check({report_path!r}, {repair_root!r}, {baseline_path!r})))
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.dirname(os.path.dirname(__file__)))]
        + [p for p in sys.path if p and os.path.isdir(p)]
    )
    completed = subprocess.run(
        [sys.executable, "-c", child],
        capture_output=True,
        text=True,
        env=env,
        cwd=work_dir,
    )
    assert completed.returncode == 0, completed.stderr
    child_result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert child_result["healthy_checked"] == 6
    reasons = sorted(child_result["corrupt"].values())
    assert reasons == ["compressed_stream_truncated", "decompression_checksum_failed"], reasons
    for diagnostic in child_result["corrupt_offsets"]:
        assert diagnostic["compressed_offset"] is not None
        assert diagnostic["compressed_end"] is not None
        assert diagnostic["compressed_end"] >= diagnostic["compressed_offset"]

    # The damaged files must not appear in the repaired cache.
    repaired_outputs = _cache_outputs(repair_root)
    assert len(repaired_outputs) == 6, repaired_outputs
    for damaged_path in damaged:
        rel = os.path.relpath(damaged_path, os.path.join(cache_root, "joblib"))
        assert not os.path.exists(os.path.join(repair_root, "joblib", rel))

    return {
        "cache_bytes": sum(
            os.path.getsize(os.path.join(dirpath, filename))
            for dirpath, _, filenames in os.walk(cache_root)
            for filename in filenames
        ),
        "summary": report.summary,
        "child": child_result,
        "original_unchanged": True,
    }


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2, default=str))
