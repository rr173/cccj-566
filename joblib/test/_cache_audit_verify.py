"""Fresh-process verification for the large cache audit fixture.

Usage::

    python -P _cache_audit_verify.py <report_path> <repair_root>

Reopens the report and the repair index from disk, reloads every healthy
result *by its original result id* from the repaired cache, and checks the
value fingerprint and the file digest against what the audit recorded.  It
also confirms that the corrupt entries carry a locatable offset and are not
present in the repaired cache.  Prints one JSON object on stdout.

The script deliberately avoids importing joblib's ``Memory`` machinery for
the value comparison and instead uses the same isolated worker entry point as
the audit, so it works without knowing the function source.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from joblib.cache_audit import load_audit_report, load_repair_index  # noqa: E402
from joblib.cache_audit import _run_worker  # noqa: E402


def main(report_path, repair_root):
    report = load_audit_report(report_path)
    index = load_repair_index(report.repair["index_path"])
    repaired_location = os.path.join(repair_root, "joblib")

    healthy_ids = set(report.result_ids("healthy"))
    corrupt_ids = set(report.result_ids("corrupt"))
    indexed_ids = {entry["result_id"] for entry in index["entries"]}
    assert healthy_ids == indexed_ids, (healthy_ids - indexed_ids, indexed_ids - healthy_ids)

    values_ok = 0
    for entry in index["entries"]:
        answer = _run_worker(
            {
                "action": "load_by_id",
                "location": repaired_location,
                "call_id": [entry["func_id"], entry["args_id"]],
                "expected_fingerprint": entry["value_fingerprint"],
                "expected_raw_digest": entry["raw_sha256"],
            },
            timeout=600,
        )
        assert answer.get("status") == "ok", (entry["result_id"], answer)
        assert answer.get("matches_expected") is True, (entry["result_id"], answer)
        assert answer.get("matches_file_digest") is True, (entry["result_id"], answer)
        values_ok += 1

    # Corrupt results must not be present in the repaired cache and must
    # carry a locatable diagnostic.
    diagnostics = {}
    for result_id in corrupt_ids:
        entry = report.entry(result_id)
        ranges = entry["file_byte_ranges"]
        assert ranges.get("compressed_offset") is not None, entry
        assert ranges.get("compressed_end") is not None, entry
        diagnostics[result_id] = {
            "reason": entry["reason"],
            "compression": entry["compression"],
            "compressed_offset": ranges["compressed_offset"],
            "compressed_end": ranges["compressed_end"],
        }
        rel_dir = entry["relative_path"]
        output = os.path.join(repaired_location, *rel_dir.split("/"), "output.pkl")
        assert not os.path.exists(output), output

    # The report itself must be internally consistent and reopenable.
    assert report.summary["total"] == len(report.entries)
    assert report.to_dict()["schema"] == "joblib-cache-audit"
    return {
        "healthy_values_ok": values_ok,
        "corrupt_diagnostics": diagnostics,
        "summary": report.summary,
    }


if __name__ == "__main__":
    report_path, repair_root = sys.argv[1:3]
    print(json.dumps(main(report_path, repair_root)))
