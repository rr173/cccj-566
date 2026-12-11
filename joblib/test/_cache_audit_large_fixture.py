"""Build a >1 GiB cache fixture and audit it with an RSS ceiling.

Run as::

    python _cache_audit_large_fixture.py <cache_root> <report_path> \
        <repair_root> <rss_log>

The fixture has 8 healthy results using every supported compression format
and 2 corrupt results at different positions.  RSS is sampled for the whole
process tree (auditor plus short-lived workers) by polling ``/proc``.

The cache layout is written directly with :func:`joblib.dump`, which is
equivalent to what :class:`joblib.Memory` produces:
``<func_id>/<3 hex>/<29 hex>/output.pkl`` plus ``metadata.json`` and a shared
``func_code.py``.
"""

import gc
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib  # noqa: E402
from joblib.hashing import hash as joblib_hash  # noqa: E402
from joblib.cache_audit import audit_cache  # noqa: E402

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


def _child_env():
    env = dict(os.environ)
    roots = [
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ] + [p for p in sys.path if p and os.path.isdir(p)]
    existing = env.get("PYTHONPATH")
    if existing:
        roots.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(roots)
    return env


def _proc_rss(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return 0
    return 0


def _tree_rss(pid):
    total = _proc_rss(pid)
    try:
        with open(f"/proc/{pid}/task/{pid}/children", "r", encoding="utf-8") as fh:
            children = fh.read().split()
    except OSError:
        children = []
    for child in children:
        total += _proc_rss(int(child))
    return total


class RssSampler(threading.Thread):
    """Sample the combined RSS of the auditor and its short-lived workers.

    Worker processes are children of the auditor, so ``_tree_rss`` includes
    them while they run.  The measured *delta* is the peak tree RSS minus the
    tree RSS taken just before ``audit_cache`` is called, which is the number
    the acceptance criteria care about.
    """

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop_event = threading.Event()
        self.peak = 0
        self.samples = 0

    def run(self):
        while not self.stop_event.is_set():
            rss = _tree_rss(self.pid)
            if rss:
                self.peak = max(self.peak, rss)
                self.samples += 1
            time.sleep(0.002)


def _write_result(cache_root, func_id, args_id, value, compress):
    shard, tail = args_id[:3], args_id[3:]
    directory = os.path.join(cache_root, "joblib", *func_id.split("/"), shard, tail)
    os.makedirs(directory, exist_ok=True)
    output = os.path.join(directory, "output.pkl")
    joblib.dump(value, output, compress=compress)
    metadata = {
        "duration": 1.0,
        "input_args": {"tag": repr(args_id)},
        "time": time.time(),
    }
    with open(os.path.join(directory, "metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh)
    return directory, output


def build(cache_root, sizes_mib):
    os.makedirs(cache_root, exist_ok=True)
    func_id = "acceptance_module/generate"
    func_dir = os.path.join(cache_root, "joblib", *func_id.split("/"))
    os.makedirs(func_dir, exist_ok=True)
    with open(os.path.join(func_dir, "func_code.py"), "w", encoding="utf-8") as fh:
        fh.write("# first line: -1\ndef generate(tag):\n    pass\n")

    rng = np.random.default_rng(0)
    # Ten results, all compressed, cycling through every supported format so
    # the "compression from actual bytes" detection is exercised.
    compressors = [
        "zlib",
        ("gzip", 1),
        ("bz2", 1),
        ("xz", 1),
        "zlib",
        ("gzip", 3),
        ("bz2", 3),
        ("xz", 3),
        "zlib",
        ("gzip", 3),
    ]
    outputs = []
    for index, (compress, size_mib) in enumerate(zip(compressors, sizes_mib)):
        # Distinct values, so every result gets a distinct argument id.
        block = rng.standard_normal(size_mib * MIB // 8)
        args_id = joblib_hash({"tag": index, "size": size_mib})
        directory, output = _write_result(
            cache_root, func_id, args_id, {"tag": index, "block": block}, compress
        )
        outputs.append(output)
        del block
        gc.collect()
    return outputs


def corrupt(outputs):
    """Corrupt two results at different positions.

    Both targets are compressed so the damage is detectable without a
    per-file checksum: one is truncated (stream ends early), the other has a
    bit flip in the middle (container checksum failure).  A different file is
    chosen for each so the damage is not concentrated in one place.
    """
    from joblib._cache_audit_io import compression_from_magic

    def compression(path):
        with open(path, "rb") as fh:
            return compression_from_magic(fh.read(32))[0]

    compressed = sorted(
        (path for path in outputs if compression(path) != "none"),
        key=os.path.getsize,
    )
    # ``len // 3`` (truncation target) and ``-1`` (checksum target) are at
    # opposite ends of the size ordering.
    medium = compressed[len(compressed) // 3]
    large = compressed[-1]
    with open(medium, "rb") as fh:
        data = fh.read()
    with open(medium, "wb") as fh:
        fh.write(data[: max(1, len(data) * 2 // 3)])
    with open(large, "rb") as fh:
        data = bytearray(fh.read())
    data[len(data) // 3] ^= 0xFF
    with open(large, "wb") as fh:
        fh.write(data)
    return medium, large


def main():
    cache_root, report_path, repair_root, rss_log = sys.argv[1:5]
    # 8 healthy compressed entries plus 2 that get corrupted below: roughly
    # 1 GiB of incompressible random payloads on disk, with large decoded
    # streams for the streaming reader to work through.
    sizes_mib = [128, 133, 113, 104, 128, 153, 166, 282, 143, 129]
    outputs = build(cache_root, sizes_mib)
    medium, large = corrupt(outputs)

    total_bytes = 0
    for dirpath, _, filenames in os.walk(cache_root):
        for filename in filenames:
            total_bytes += os.path.getsize(os.path.join(dirpath, filename))

    source_digest = _tree_digest(cache_root)

    gc.collect()
    baseline = _tree_rss(os.getpid())
    sampler = RssSampler(os.getpid())
    sampler.start()
    started = time.time()
    try:
        report = audit_cache(
            cache_root,
            report_path=report_path,
            repair_to=repair_root,
            timeout=3600,
        )
    finally:
        sampler.stop_event.set()
        sampler.join()
    if report is None:  # pragma: no cover - audit_cache always returns
        raise AssertionError("audit aborted before verification")
    if _tree_digest(cache_root) != source_digest:
        raise AssertionError("audit or repair modified the original cache")

    # Reopen the report and the repaired cache in a *fresh* process and check
    # every healthy value against the audit's own fingerprint.
    verify_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache_audit_verify.py")
    verify = subprocess.run(
        [sys.executable, "-P", verify_script, report_path, repair_root],
        capture_output=True,
        text=True,
        env=_child_env(),
    )
    if verify.returncode != 0:
        raise AssertionError(verify.stderr[-4000:])
    verify_result = json.loads(verify.stdout.strip().splitlines()[-1])

    elapsed = time.time() - started
    peak = sampler.peak
    with open(rss_log, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "baseline_rss": baseline,
                "peak_rss": peak,
                "delta_rss": peak - baseline,
                "samples": sampler.samples,
                "elapsed_seconds": elapsed,
                "cache_bytes": total_bytes,
                "summary": report.summary,
                "corrupt_truncated": medium,
                "corrupt_checksum": large,
                "fresh_process_verification": verify_result,
            },
            fh,
            indent=2,
        )
    print(
        json.dumps(
            {
                "cache_gib": total_bytes / 2**30,
                "delta_mib": (peak - baseline) / 2**20,
                "elapsed": elapsed,
                "summary": report.summary,
                "fresh_process_verification": verify_result,
            }
        )
    )


if __name__ == "__main__":
    main()
