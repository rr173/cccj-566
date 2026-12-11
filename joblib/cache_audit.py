"""Read-only audit and optional repair of a :class:`joblib.Memory` cache.

The audit entry point walks the on-disk layout produced by
:class:`~joblib._store_backends.FileSystemStoreBackend`
(``<func>/<3 hex>/<29 hex>/output.pkl`` and the legacy
``<func>/<32 hex>/output.pkl``), inspects ``output.pkl``, ``metadata.json``
and ``func_code.py`` and classifies every result into one of four categories:

``healthy``
    Every companion file is present and valid, ``output.pkl`` was fully
    reopened by an independent process, the value reloaded *by its original
    result id* has the same fingerprint, and no file changed during the
    audit.
``corrupt``
    ``output.pkl`` (or a companion file that is present) contains
    definitively invalid data: unknown compression magic, truncated
    compressed stream, decompression checksum failure, a pickle that ends
    before its object boundary, trailing bytes the unpickler did not consume,
    or a ``metadata.json`` that is not valid JSON.
``missing_companions``
    The result directory lacks one of the files joblib writes next to
    ``output.pkl`` (``metadata.json`` or ``func_code.py``), or lacks
    ``output.pkl`` itself and is not currently being written.
``undetermined``
    The result cannot be judged safely: it is being written by another
    process, a file changed while it was audited, the worker process crashed
    or timed out, or the compression format is known but unsupported.

Auditing never writes to the cache directory.  Each result is verified in a
fresh Python process that streams decompression in bounded chunks, so the
auditing process never holds a decompressed result in memory and a corrupt
pickle cannot take it down.

The optional repair mode copies only ``healthy`` results (``output.pkl`` and
the complete companion files) into a new cache root, writes an index that
lists only those results, and publishes the new root, the index and the
report together, only after all three have been read back successfully.  If
any rename fails, the already-published pieces are rolled back; the original
cache is never modified.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

AUDIT_SCHEMA = "joblib-cache-audit"
AUDIT_VERSION = 1

HEALTHY = "healthy"
CORRUPT = "corrupt"
MISSING_COMPANIONS = "missing_companions"
UNDETERMINED = "undetermined"
CATEGORIES = (HEALTHY, CORRUPT, MISSING_COMPANIONS, UNDETERMINED)

# Reasons are stable identifiers so that callers can act on them without
# parsing human-readable messages.
REASON_MISSING_OUTPUT = "missing_output_pkl"
REASON_MISSING_METADATA = "missing_metadata"
REASON_MISSING_FUNC_CODE = "missing_func_code"
REASON_WRITE_IN_PROGRESS = "write_in_progress"
REASON_CONTENT_UNSTABLE = "content_unstable"
REASON_UNKNOWN_MAGIC = "unknown_compression_magic"
REASON_EMPTY_FILE = "empty_file"
REASON_TRUNCATED_STREAM = "compressed_stream_truncated"
REASON_CHECKSUM_FAILED = "decompression_checksum_failed"
REASON_PICKLE_TRUNCATED = "pickle_truncated"
REASON_PICKLE_TRAILING = "pickle_trailing_bytes"
REASON_COMPRESSED_TRAILING = "compressed_trailing_bytes"
REASON_PICKLE_DECODING = "pickle_decoding_error"
REASON_METADATA_INVALID = "metadata_invalid_json"
REASON_METADATA_UNREADABLE = "metadata_unreadable"
REASON_FUNC_CODE_UNREADABLE = "func_code_unreadable"
REASON_DUPLICATE_RESULT = "duplicate_result_id"
REASON_UNSUPPORTED_COMPRESSION = "unsupported_compression"
REASON_ID_LOAD_FAILED = "id_load_failed"
REASON_ID_LOAD_MISMATCH = "id_load_value_mismatch"
REASON_WORKER_CRASHED = "verification_worker_crashed"
REASON_WORKER_TIMEOUT = "verification_worker_timeout"
REASON_WORKER_ERROR = "verification_worker_error"
REASON_IO_ERROR = "io_error"

CORRUPT_REASONS = frozenset(
    {
        REASON_UNKNOWN_MAGIC,
        REASON_EMPTY_FILE,
        REASON_TRUNCATED_STREAM,
        REASON_CHECKSUM_FAILED,
        REASON_PICKLE_TRUNCATED,
        REASON_PICKLE_TRAILING,
        REASON_COMPRESSED_TRAILING,
        REASON_PICKLE_DECODING,
        REASON_METADATA_INVALID,
        REASON_FUNC_CODE_UNREADABLE,
        REASON_ID_LOAD_FAILED,
        REASON_ID_LOAD_MISMATCH,
    }
)
MISSING_COMPANION_REASONS = frozenset(
    {
        REASON_MISSING_OUTPUT,
        REASON_MISSING_METADATA,
        REASON_MISSING_FUNC_CODE,
        REASON_METADATA_UNREADABLE,
    }
)
UNDETERMINED_REASONS = frozenset(
    {
        REASON_WRITE_IN_PROGRESS,
        REASON_CONTENT_UNSTABLE,
        REASON_DUPLICATE_RESULT,
        REASON_UNSUPPORTED_COMPRESSION,
        REASON_WORKER_CRASHED,
        REASON_WORKER_TIMEOUT,
        REASON_WORKER_ERROR,
        REASON_IO_ERROR,
    }
)

_TEMP_NAME_RE = re.compile(r"\.[0-9a-f]{32}-\d+-\d+$")
_COMPANION_NAMES = ("output.pkl", "metadata.json")
_MAX_METADATA_BYTES = 8 * 1024 * 1024
_MAX_FUNC_CODE_BYTES = 8 * 1024 * 1024
_MAX_METADATA_ARG_CHARS = 200
_MAX_METADATA_ARGS = 32
_MAX_EXCEPTION_MESSAGE = 2000
_WORKER_STDERR_TAIL = 8192
_COPY_CHUNK = 1024 * 1024
_IN_PROGRESS_GRACE_SECONDS = 2.0


class CacheAuditError(Exception):
    """Raised when the audit cannot be started or its report is invalid."""


class CacheRepairError(CacheAuditError):
    """Raised when repair output could not be published atomically."""


class ReportLoadError(CacheAuditError):
    """Raised when a report file cannot be reopened or has a bad schema."""


# ---------------------------------------------------------------------------
# Small helpers


def _is_hex(value, length):
    if len(value) != length:
        return False
    try:
        # ``bytes.fromhex`` only accepts an even number of digits; the
        # sharded layout uses a 29-character suffix.
        bytes.fromhex(value + "0" if length % 2 else value)
    except ValueError:
        return False
    return True


def _is_temp_name(name):
    """Whether ``name`` is a joblib temporary file for an atomic write."""
    return bool(_TEMP_NAME_RE.search(name))


def _fsync_file(path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_json(path, payload):
    """Write ``payload`` as JSON and atomically replace ``path``."""
    path = os.path.abspath(os.fspath(path))
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=os.path.basename(path) + ".", suffix=".tmp", dir=directory or None
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(directory or ".")
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _sha256_file(path, chunk_size=_COPY_CHUNK):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _stat_signature(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)


def _read_file_capped(path, cap):
    """Return ``(data, truncated, error)`` reading at most ``cap + 1`` bytes."""
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return None, False, exc
    try:
        with open(path, "rb") as fh:
            data = fh.read(cap + 1)
    except OSError as exc:
        return None, False, exc
    truncated = len(data) > cap or size > cap
    if truncated:
        data = data[:cap]
    return data, truncated, None


def _short_repr(value):
    text = repr(value)
    if len(text) > _MAX_METADATA_ARG_CHARS:
        text = text[: _MAX_METADATA_ARG_CHARS - 3] + "..."
    return text


def _summarize_metadata(raw_bytes, parse_error, truncated):
    summary = {
        "size": len(raw_bytes) if raw_bytes is not None else 0,
        "valid_json": False,
        "truncated_read": bool(truncated),
        "keys": [],
    }
    if parse_error is not None:
        summary["error"] = f"{type(parse_error).__name__}: {parse_error}"[
            :_MAX_EXCEPTION_MESSAGE
        ]
        return summary
    try:
        metadata = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"[:_MAX_EXCEPTION_MESSAGE]
        return summary
    summary["valid_json"] = True
    if not isinstance(metadata, dict):
        summary["keys"] = []
        summary["type"] = type(metadata).__name__
        return summary
    summary["keys"] = sorted(str(key) for key in metadata.keys())
    if "duration" in metadata:
        try:
            summary["duration"] = float(metadata["duration"])
        except (TypeError, ValueError):
            summary["duration"] = _short_repr(metadata["duration"])
    if "time" in metadata:
        try:
            summary["time"] = float(metadata["time"])
        except (TypeError, ValueError):
            summary["time"] = _short_repr(metadata["time"])
    input_args = metadata.get("input_args")
    if isinstance(input_args, dict):
        items = list(input_args.items())
        summary["input_args_count"] = len(items)
        summary["input_args"] = {
            str(key): _short_repr(value)
            for key, value in items[:_MAX_METADATA_ARGS]
        }
        summary["input_args_truncated"] = len(items) > _MAX_METADATA_ARGS
    return summary


def _normalize_filter(result_ids):
    """Normalize the optional result-id filter into a list of matchers."""
    if result_ids is None:
        return None
    if isinstance(result_ids, (str, bytes, tuple)) or hasattr(result_ids, "__fspath__"):
        result_ids = [result_ids]
    matchers = []
    for item in result_ids:
        if isinstance(item, bytes):
            item = item.decode("utf-8", "surrogateescape")
        if isinstance(item, os.PathLike):
            item = os.fspath(item)
        if isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError(
                    "A result id tuple must be (func_id, args_id), got %r" % (item,)
                )
            func_id, args_id = (str(part) for part in item)
            func_id = func_id.replace(os.sep, "/").strip("/")
            args_id = args_id.replace(os.sep, "/").strip("/")
            # A call id may already contain the shard (args are 32 hex).
            shard = args_id[:3]
            matchers.append(
                {
                    "kind": "exact",
                    "result_id": f"{func_id}/{args_id}",
                    "relative_paths": {
                        f"{func_id}/{shard}/{args_id[3:]}",
                        f"{func_id}/{args_id}",
                    },
                }
            )
            continue
        text = str(item).replace(os.sep, "/").strip("/")
        if not text:
            raise ValueError("Empty result id given to audit_cache")
        wildcard = any(char in text for char in "*?[")
        matchers.append(
            {
                "kind": "wildcard" if wildcard else "exact",
                "result_id": text,
                "relative_paths": {text},
            }
        )
    return matchers


def _matches_filter(matchers, entry):
    if not matchers:
        return True
    candidates = {entry["result_id"], entry["relative_path"]}
    candidates.add(entry["args_id"])
    candidates.add(f"{entry['func_id']}/{entry['args_id']}")
    for path in entry.get("alternate_paths", []):
        candidates.add(path)
    for matcher in matchers:
        if matcher["kind"] == "exact":
            if matcher["result_id"] in candidates:
                return True
            if candidates & matcher["relative_paths"]:
                return True
        else:
            for candidate in candidates:
                if fnmatch.fnmatchcase(candidate, matcher["result_id"]):
                    return True
    return False


# ---------------------------------------------------------------------------
# Report object


class CacheAuditReport:
    """Reopenable view over an audit report written by :func:`audit_cache`."""

    def __init__(self, data):
        self._data = data

    @classmethod
    def load(cls, path):
        """Reopen a report file in a new process (no joblib state required)."""
        try:
            with open(os.fspath(path), "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            raise ReportLoadError(f"Cannot read audit report {path!r}: {exc}") from exc
        if not isinstance(data, dict) or data.get("schema") != AUDIT_SCHEMA:
            raise ReportLoadError(f"{path!r} is not a joblib cache audit report")
        if data.get("version") != AUDIT_VERSION:
            raise ReportLoadError(
                f"Unsupported audit report version {data.get('version')!r}"
            )
        if not isinstance(data.get("entries"), list):
            raise ReportLoadError("Audit report has no entries list")
        if not isinstance(data.get("categories"), dict):
            raise ReportLoadError("Audit report has no categories section")
        return cls(data)

    @property
    def path(self):
        return self._data.get("report_path")

    @property
    def cache_root(self):
        return self._data.get("cache_root")

    @property
    def cache_location(self):
        return self._data.get("cache_location")

    @property
    def summary(self):
        return self._data["summary"]

    @property
    def categories(self):
        return self._data["categories"]

    @property
    def entries(self):
        return self._data["entries"]

    @property
    def repair(self):
        return self._data.get("repair")

    @property
    def healthy_entries(self):
        return [entry for entry in self.entries if entry["category"] == HEALTHY]

    def result_ids(self, category=None):
        if category is None:
            return [entry["result_id"] for entry in self.entries]
        return [
            entry["result_id"]
            for entry in self.entries
            if entry["category"] == category
        ]

    def entry(self, result_id):
        for entry in self.entries:
            if entry["result_id"] == result_id:
                return entry
        raise KeyError(result_id)

    def to_dict(self):
        return self._data

    def __repr__(self):
        counts = {name: self.summary.get(name, 0) for name in CATEGORIES}
        return f"CacheAuditReport(path={self.path!r}, summary={counts!r})"


# ---------------------------------------------------------------------------
# Discovery


def _root_layout(cache_root):
    """Return ``(cache_root, backend_location, kind)``.

    ``cache_root`` may either be the directory handed to ``Memory`` (which
    then contains a ``joblib`` subdirectory) or the backend location itself.
    """
    cache_root = os.path.abspath(os.fspath(cache_root))
    if not os.path.isdir(cache_root):
        raise CacheAuditError(f"Cache root {cache_root!r} is not a directory")
    candidate = os.path.join(cache_root, "joblib")
    if os.path.isdir(candidate):
        return cache_root, candidate, "memory_root"
    return cache_root, cache_root, "store_location"


def _result_dir_parts(relative_path):
    """Split a result directory path and validate joblib's on-disk layout."""
    parts = relative_path.split("/")
    if len(parts) < 3:
        return None
    args_dir = parts[-1]
    func_parts = parts[:-1]
    if _is_hex(args_dir, 32):
        args_id = args_dir
        layout = "legacy"
    elif _is_hex(args_dir, 29) and _is_hex(func_parts[-1], 3):
        args_id = func_parts[-1] + args_dir
        func_parts = func_parts[:-1]
        layout = "sharded"
    else:
        return None
    if not func_parts:
        return None
    func_id = "/".join(func_parts)
    return {
        "func_id": func_id,
        "args_id": args_id,
        "layout": layout,
        "relative_path": relative_path,
    }


def _contains_candidate_file(directory):
    try:
        names = os.listdir(directory)
    except OSError:
        return False
    for name in names:
        if name in _COMPANION_NAMES:
            return True
        if _is_temp_name(name) and (
            name.startswith("output.pkl.") or name.startswith("metadata.json.")
        ):
            # A temporary sibling means an atomic write is in flight; the
            # directory must not be called abandoned.
            return True
    return False


def _discover_results(backend_location):
    """Walk ``backend_location`` and describe every result directory found.

    A directory whose name encodes a 32-hex argument id (possibly sharded as
    ``abc/def...``) is considered *complete-looking*.  An argument directory
    with no ``output.pkl`` and no temporary siblings is reported separately as
    an unfinished write so that it is never mistaken for a healthy result.
    """
    results = []
    for dirpath, dirnames, filenames in os.walk(backend_location):
        dirnames.sort()
        rel = os.path.relpath(dirpath, backend_location)
        if rel == ".":
            continue
        rel = rel.replace(os.sep, "/")
        parts = _result_dir_parts(rel)
        if parts is None:
            continue
        has_output = "output.pkl" in filenames
        if not has_output and not _contains_candidate_file(dirpath):
            parts["empty_directory"] = True
        parts["absolute_path"] = dirpath
        parts["result_id"] = f"{parts['func_id']}/{parts['args_id']}"
        results.append(parts)
    results.sort(key=lambda item: item["result_id"])
    return results


def _load_func_code(func_id, backend_location):
    return os.path.join(backend_location, *func_id.split("/"), "func_code.py")


# ---------------------------------------------------------------------------
# Worker orchestration


_WORKER_BOOTSTRAP = r"""
import json
import os
import sys

root = os.environ.get("JOBLIB_AUDIT_PACKAGE_PARENT")
if root:
    sys.path.insert(0, root)
from joblib._cache_audit_worker import main
raise SystemExit(main(["--request-json", sys.argv[1]]))
"""


def _worker_env():
    env = os.environ.copy()
    package_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["JOBLIB_AUDIT_PACKAGE_PARENT"] = package_parent
    # Keep the interpreter that is running the audit, including any runtime
    # sys.path entries (development checkouts, vendored environments).
    paths = [p for p in sys.path if p and os.path.isdir(p)]
    existing = env.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    # Avoid threaded BLAS pools and progress output in the short-lived worker.
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    return env


def _worker_command(python, payload):
    # ``-c`` keeps the script directory off sys.path.  ``-P`` (Python 3.11+)
    # additionally stops the current directory from being added, which is what
    # protects the worker from a planted ``json.py`` next to the cache.
    command = [python or sys.executable]
    if sys.version_info >= (3, 11):
        command.append("-P")
    command += ["-c", _WORKER_BOOTSTRAP, payload]
    return command


def _run_worker(request, timeout, python=None):
    """Run one request in a fresh Python process and return its JSON answer."""
    payload = json.dumps(request)
    command = _worker_command(python, payload)
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            env=_worker_env(),
            close_fds=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "reason": REASON_WORKER_TIMEOUT,
            "exceptions": [
                {"type": "TimeoutExpired", "message": f"worker exceeded {timeout}s"}
            ],
        }
    except OSError as exc:
        return {
            "status": "error",
            "reason": REASON_WORKER_CRASHED,
            "exceptions": [
                {"type": type(exc).__name__, "message": str(exc)[:_MAX_EXCEPTION_MESSAGE]}
            ],
        }
    stderr_tail = completed.stderr[-_WORKER_STDERR_TAIL:].decode("utf-8", "replace")
    if completed.returncode != 0:
        return {
            "status": "error",
            "reason": REASON_WORKER_CRASHED,
            "returncode": completed.returncode,
            "stderr_tail": stderr_tail,
            "exceptions": [
                {
                    "type": "WorkerExit",
                    "message": f"worker exited with {completed.returncode}",
                }
            ],
        }
    try:
        answer = json.loads(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {
            "status": "error",
            "reason": REASON_WORKER_CRASHED,
            "stderr_tail": stderr_tail,
            "stdout_tail": completed.stdout[-_WORKER_STDERR_TAIL:].decode(
                "utf-8", "replace"
            ),
            "exceptions": [
                {"type": "ValueError", "message": "worker produced invalid JSON"}
            ],
        }
    if stderr_tail:
        answer.setdefault("worker_stderr_tail", stderr_tail)
    return answer


# ---------------------------------------------------------------------------
# Per-result evaluation


def _category_for_worker_error(reason):
    if reason in (REASON_WORKER_CRASHED, REASON_WORKER_TIMEOUT, REASON_WORKER_ERROR):
        return UNDETERMINED
    if reason in (REASON_UNSUPPORTED_COMPRESSION,):
        return UNDETERMINED
    if reason in (REASON_IO_ERROR,):
        return UNDETERMINED
    return CORRUPT


def _ranges_from_answer(answer):
    ranges = {}
    for key in (
        "compressed_offset",
        "compressed_end",
        "decoded_offset",
        "file_size",
        "decoded_size",
        "pickle_bytes",
        "file_byte_range",
    ):
        if key in answer:
            ranges[key] = answer[key]
    if "header_range" in answer:
        ranges["header"] = answer["header_range"]
    if "members" in answer:
        ranges["members"] = answer["members"]
    return ranges


def _first_exception(answer):
    exceptions = answer.get("exceptions") or []
    if not exceptions:
        return None
    first = exceptions[0]
    return {
        "type": first.get("type"),
        "message": str(first.get("message", ""))[:_MAX_EXCEPTION_MESSAGE],
    }


def _audit_output_only(entry, output_path, backend_location, timeout, python):
    """Run the structural verifier on output.pkl and record its diagnosis.

    Used when a companion file is already known to be unusable: the entry is
    corrupt either way, but the report should still describe output.pkl.
    """
    entry["compression"] = entry.get("compression")
    answer = _run_worker(
        {"action": "verify_file", "path": os.path.abspath(output_path)},
        timeout,
        python,
    )
    entry["compression"] = answer.get("compression")
    entry["magic_hex"] = answer.get("magic_hex") or answer.get("magic")
    entry["file_byte_ranges"] = _ranges_from_answer(answer)
    entry["output_diagnostic"] = {
        key: answer[key]
        for key in (
            "status",
            "reason",
            "decoded_offset",
            "compressed_offset",
            "compressed_end",
            "exceptions",
            "stream",
            "worker_stderr_tail",
            "returncode",
            "stdout_tail",
        )
        if key in answer
    }
    if answer.get("status") == "ok":
        entry["compression_confirmed_from_bytes"] = True
        entry["value_fingerprint"] = answer.get("value_fingerprint")
        entry["decoded_size"] = answer.get("decoded_size")
        entry["raw_sha256"] = answer.get("raw_sha256")
        entry["pickle_digest"] = answer.get("pickle_digest")
    else:
        entry["problems"].append(answer.get("reason") or REASON_PICKLE_DECODING)
    return entry


def _evaluate_result(
    result,
    backend_location,
    *,
    timeout,
    python,
    verify_id,
):
    """Inspect one result directory without ever writing to it."""
    directory = result["absolute_path"]
    func_id = result["func_id"]
    args_id = result["args_id"]
    result_id = result["result_id"]

    def rel(path):
        return os.path.relpath(path, backend_location).replace(os.sep, "/")

    entry = {
        "result_id": result_id,
        "func_id": func_id,
        "args_id": args_id,
        "layout": result["layout"],
        "relative_path": result["relative_path"],
        "directory": directory,
        "files": {},
        "compression": None,
        "compression_confirmed_from_bytes": False,
        "magic_hex": None,
        "file_byte_ranges": {},
        "metadata_summary": None,
        "func_code_summary": None,
        "value_fingerprint": None,
        "category": None,
        "reason": None,
        "message": None,
        "problems": [],
        "verified_by_id": False,
        "content_stable": False,
    }

    output_path = os.path.join(directory, "output.pkl")
    metadata_path = os.path.join(directory, "metadata.json")
    func_code_path = _load_func_code(func_id, backend_location)

    # --- existence and companion checks ---------------------------------
    try:
        st = os.stat(directory)
    except OSError as exc:
        entry["category"] = UNDETERMINED
        entry["reason"] = REASON_IO_ERROR
        entry["message"] = str(exc)
        return entry

    if result.get("empty_directory") and not os.path.exists(output_path):
        # joblib creates the directory, then writes output.pkl to a temporary
        # sibling and renames it into place, so a directory without output.pkl
        # may be a write in progress.  It is reported as missing only once it
        # has been quiet for longer than the grace period.
        age = time.time() - st.st_mtime
        if age < _IN_PROGRESS_GRACE_SECONDS:
            entry["category"] = UNDETERMINED
            entry["reason"] = REASON_WRITE_IN_PROGRESS
            entry["message"] = "result directory is being created"
        else:
            entry["category"] = MISSING_COMPANIONS
            entry["reason"] = REASON_MISSING_OUTPUT
            entry["message"] = "output.pkl is absent"
        entry["files"]["output.pkl"] = {"exists": False}
        entry["files"]["metadata.json"] = {"exists": os.path.exists(metadata_path)}
        entry["files"]["func_code.py"] = {"exists": os.path.exists(func_code_path)}
        entry["problems"].append(entry["reason"])
        return entry

    output_exists = os.path.exists(output_path)
    metadata_exists = os.path.exists(metadata_path)
    func_code_exists = os.path.exists(func_code_path)

    entry["files"]["output.pkl"] = {
        "exists": output_exists,
        "relative_path": rel(output_path),
        "size": os.path.getsize(output_path) if output_exists else None,
    }
    entry["files"]["metadata.json"] = {
        "exists": metadata_exists,
        "relative_path": rel(metadata_path),
        "size": os.path.getsize(metadata_path) if metadata_exists else None,
    }
    entry["files"]["func_code.py"] = {
        "exists": func_code_exists,
        "relative_path": rel(func_code_path),
        "size": os.path.getsize(func_code_path) if func_code_exists else None,
    }

    missing = []
    if not output_exists:
        missing.append(REASON_MISSING_OUTPUT)
    if not metadata_exists:
        missing.append(REASON_MISSING_METADATA)
    if not func_code_exists:
        missing.append(REASON_MISSING_FUNC_CODE)

    # --- companion contents ---------------------------------------------
    metadata_signature = None
    metadata_digest = None
    if metadata_exists:
        raw, truncated, error = _read_file_capped(metadata_path, _MAX_METADATA_BYTES)
        metadata_signature = _stat_signature(metadata_path)
        if raw is not None and not truncated:
            metadata_digest = hashlib.sha256(raw).hexdigest()
        if error is not None:
            entry["metadata_summary"] = {
                "size": 0,
                "valid_json": False,
                "error": str(error),
            }
            missing.append(REASON_METADATA_UNREADABLE)
        else:
            entry["metadata_summary"] = _summarize_metadata(raw, None, truncated)
            if truncated:
                entry["metadata_summary"]["error"] = (
                    f"metadata.json larger than {_MAX_METADATA_BYTES} bytes"
                )
            if not entry["metadata_summary"]["valid_json"]:
                missing.append(REASON_METADATA_INVALID)

    func_code_digest = None
    if func_code_exists:
        raw, truncated, error = _read_file_capped(
            func_code_path, _MAX_FUNC_CODE_BYTES
        )
        if raw is not None and not truncated:
            func_code_digest = hashlib.sha256(raw).hexdigest()
        summary = {"size": len(raw) if raw is not None else 0, "readable": error is None}
        if truncated:
            summary["truncated_read"] = True
        if error is not None:
            summary["error"] = str(error)
            missing.append(REASON_FUNC_CODE_UNREADABLE)
        else:
            try:
                summary["text_preview"] = raw[:200].decode("utf-8", "replace")
            except Exception:  # pragma: no cover - decode never raises here
                summary["text_preview"] = ""
        entry["func_code_summary"] = summary

    entry["companion_digests"] = {
        "metadata.json": metadata_digest,
        "func_code.py": func_code_digest,
    }

    if missing:
        entry["problems"].extend(missing)
        entry["message"] = "missing or unusable " + ", ".join(sorted(missing))
        if REASON_WRITE_IN_PROGRESS in missing:
            entry["category"] = UNDETERMINED
            entry["reason"] = REASON_WRITE_IN_PROGRESS
            return entry
        # A missing companion is reported as such.  A companion that is
        # present but holds definitively invalid data is corruption,
        # because the bytes on disk are the problem, not an absent file.
        corrupt_reason = next(
            (
                reason
                for reason in missing
                if reason in (REASON_METADATA_INVALID, REASON_FUNC_CODE_UNREADABLE)
            ),
            None,
        )
        if corrupt_reason is not None:
            entry["category"] = CORRUPT
            entry["reason"] = corrupt_reason
            # Still verify output.pkl so the report carries its diagnosis.
            _audit_output_only(entry, output_path, backend_location, timeout, python)
            if not _check_content_stability(
                entry,
                {
                    "output.pkl": (output_path, _stat_signature(output_path)),
                    "metadata.json": (metadata_path, metadata_signature),
                    "func_code.py": (func_code_path, _stat_signature(func_code_path)),
                },
            ):
                return entry
            entry["category"] = CORRUPT
            entry["reason"] = corrupt_reason
            entry["message"] = "missing or unusable " + ", ".join(sorted(missing))
            return entry
        entry["category"] = MISSING_COMPANIONS
        entry["reason"] = (
            REASON_MISSING_OUTPUT
            if REASON_MISSING_OUTPUT in missing
            else missing[0]
        )
        return entry

    # --- output.pkl ------------------------------------------------------
    before_signatures = {
        "output.pkl": (output_path, _stat_signature(output_path)),
        "metadata.json": (metadata_path, metadata_signature),
        "func_code.py": (func_code_path, _stat_signature(func_code_path)),
    }
    try:
        output_size = os.path.getsize(output_path)
    except OSError as exc:
        entry["category"] = UNDETERMINED
        entry["reason"] = REASON_IO_ERROR
        entry["message"] = str(exc)
        return entry
    if output_size == 0:
        entry["category"] = CORRUPT
        entry["reason"] = REASON_EMPTY_FILE
        entry["message"] = "output.pkl is empty"
        entry["compression"] = "empty"
        entry["problems"].append(REASON_EMPTY_FILE)
        return entry

    answer = _run_worker(
        {"action": "verify_file", "path": os.path.abspath(output_path)},
        timeout,
        python,
    )
    status = answer.get("status")
    reason = answer.get("reason")
    entry["compression"] = answer.get("compression")
    entry["magic_hex"] = answer.get("magic_hex") or answer.get("magic")
    entry["file_byte_ranges"] = _ranges_from_answer(answer)
    if status == "ok":
        entry["compression_confirmed_from_bytes"] = True
        entry["value_fingerprint"] = answer.get("value_fingerprint")
        entry["decoded_size"] = answer.get("decoded_size")
        entry["raw_sha256"] = answer.get("raw_sha256")
        entry["pickle_digest"] = answer.get("pickle_digest")
        entry["member_count"] = len(answer.get("members") or [])
        entry["metadata_summary"] = entry.get("metadata_summary")
    else:
        entry["category"] = _category_for_worker_error(reason)
        entry["reason"] = reason
        first = _first_exception(answer)
        entry["message"] = first.get("message") if first else None
        entry["problems"].append(reason)
        entry["diagnostic"] = {
            key: answer[key]
            for key in (
                "decoded_offset",
                "compressed_offset",
                "compressed_end",
                "exceptions",
                "stream",
                "worker_stderr_tail",
                "returncode",
                "stdout_tail",
            )
            if key in answer
        }
        # A structurally broken output.pkl with intact companions is still
        # judged corrupt (or undetermined for unsupported/IO problems).
        _check_content_stability(entry, before_signatures)
        return entry

    # --- reload by original result id in a fresh process ------------------
    id_answer = None
    if verify_id:
        id_answer = _run_worker(
            {
                "action": "load_by_id",
                "location": os.path.abspath(backend_location),
                "call_id": [func_id, args_id],
                "expected_fingerprint": entry["value_fingerprint"],
                "expected_pickle_digest": entry.get("pickle_digest"),
                "expected_raw_digest": entry.get("raw_sha256"),
            },
            timeout,
            python,
        )
        if id_answer.get("status") != "ok":
            entry["verified_by_id"] = False
            entry["category"] = CORRUPT
            entry["reason"] = id_answer.get("reason") or REASON_ID_LOAD_FAILED
            entry["diagnostic"] = {"load_by_id": id_answer}
            entry["message"] = "cannot reload the result by its original id"
            entry["problems"].append(REASON_ID_LOAD_FAILED)
            _check_content_stability(entry, before_signatures)
            return entry
        entry["verified_by_id"] = True
        if not id_answer.get("matches_expected", True) or not id_answer.get(
            "matches_file_digest", True
        ):
            entry["category"] = CORRUPT
            entry["reason"] = REASON_ID_LOAD_MISMATCH
            entry["message"] = (
                "value reloaded by id differs from the verified value or file"
            )
            entry["problems"].append(REASON_ID_LOAD_MISMATCH)
            _check_content_stability(entry, before_signatures)
            return entry
    else:
        # Without a reload-by-id cross-check the directory layout may be
        # legacy; verify the byte digest directly instead.
        try:
            actual = _sha256_file(output_path)
        except OSError as exc:
            entry["category"] = UNDETERMINED
            entry["reason"] = REASON_IO_ERROR
            entry["message"] = str(exc)
            return entry
        if actual != entry.get("raw_sha256"):
            entry["category"] = UNDETERMINED
            entry["reason"] = REASON_CONTENT_UNSTABLE
            entry["message"] = "output.pkl changed during the audit"
            entry["problems"].append(REASON_CONTENT_UNSTABLE)
            return entry

    # --- stability --------------------------------------------------------
    if not _check_content_stability(entry, before_signatures):
        return entry
    if verify_id and not id_answer.get("matches_file_digest", True):
        # The file changed between the structural verification and the
        # reload-by-id.  The report has no consistent content to describe.
        entry["category"] = UNDETERMINED
        entry["reason"] = REASON_CONTENT_UNSTABLE
        entry["message"] = "output.pkl changed during the audit"
        entry["content_stable"] = False
        if REASON_CONTENT_UNSTABLE not in entry["problems"]:
            entry["problems"].append(REASON_CONTENT_UNSTABLE)
        return entry

    entry["category"] = HEALTHY
    entry["reason"] = None
    entry["problems"] = []
    return entry


def _check_content_stability(entry, before_signatures):
    """Compare pre/post byte signatures; record instability on the entry.

    ``before_signatures`` maps a label to ``(path, signature)`` pairs captured
    before ``output.pkl`` was verified.
    """
    changed = []
    for label, (path, before) in before_signatures.items():
        after = _stat_signature(path)
        if before != after:
            changed.append(label)
    if changed:
        entry["category"] = UNDETERMINED
        entry["reason"] = REASON_CONTENT_UNSTABLE
        entry["message"] = "changed during audit: " + ", ".join(sorted(changed))
        if REASON_CONTENT_UNSTABLE not in entry["problems"]:
            entry["problems"].append(REASON_CONTENT_UNSTABLE)
        entry["content_stable"] = False
        return False
    entry["content_stable"] = True
    return True


# ---------------------------------------------------------------------------
# Report assembly


def _empty_categories():
    return {name: {"count": 0, "reasons": {}, "result_ids": []} for name in CATEGORIES}


def _build_report(entries, *, cache_root, backend_location, layout, report_path, started_at):
    categories = _empty_categories()
    for entry in entries:
        bucket = categories[entry["category"]]
        bucket["count"] += 1
        bucket["result_ids"].append(entry["result_id"])
        reason = entry.get("reason") or "ok"
        bucket["reasons"][reason] = bucket["reasons"].get(reason, 0) + 1
    summary = {name: categories[name]["count"] for name in CATEGORIES}
    summary["total"] = len(entries)
    return {
        "schema": AUDIT_SCHEMA,
        "version": AUDIT_VERSION,
        "created_at": time.time(),
        "started_at": started_at,
        "duration_seconds": time.time() - started_at,
        "cache_root": cache_root,
        "cache_location": backend_location,
        "layout": layout,
        "report_path": os.path.abspath(os.fspath(report_path)) if report_path else None,
        "summary": summary,
        "categories": categories,
        "entries": entries,
    }


def _verify_report_file(path):
    """Reopen a report from disk and make sure every entry is well formed."""
    report = CacheAuditReport.load(path)
    data = report.to_dict()
    seen = set()
    categories = {name: 0 for name in CATEGORIES}
    expected_reasons = {
        HEALTHY: None,
        CORRUPT: CORRUPT_REASONS,
        MISSING_COMPANIONS: MISSING_COMPANION_REASONS,
        UNDETERMINED: UNDETERMINED_REASONS,
    }
    for entry in data["entries"]:
        category = entry.get("category")
        if category not in CATEGORIES:
            raise ReportLoadError(
                f"Entry {entry.get('result_id')!r} has an invalid category"
            )
        allowed = expected_reasons[category]
        if category == HEALTHY:
            if entry.get("reason") is not None:
                raise ReportLoadError(
                    f"Healthy entry {entry['result_id']!r} has a reason"
                )
        elif entry.get("reason") not in allowed:
            raise ReportLoadError(
                f"Entry {entry['result_id']!r} has reason {entry.get('reason')!r} "
                f"which does not belong to category {category!r}"
            )
        if entry["result_id"] in seen:
            raise ReportLoadError(
                f"Duplicate result id in report: {entry['result_id']!r}"
            )
        seen.add(entry["result_id"])
        categories[entry["category"]] += 1
    for name in CATEGORIES:
        if data["summary"].get(name) != categories[name]:
            raise ReportLoadError(f"Report summary mismatch for {name!r}")
        if data["categories"][name]["count"] != categories[name]:
            raise ReportLoadError(f"Report category count mismatch for {name!r}")
        if sorted(data["categories"][name]["result_ids"]) != sorted(
            entry["result_id"]
            for entry in data["entries"]
            if entry["category"] == name
        ):
            raise ReportLoadError(f"Report category ids mismatch for {name!r}")
    if data["summary"].get("total") != len(data["entries"]):
        raise ReportLoadError("Report total does not match the number of entries")
    return report


# ---------------------------------------------------------------------------
# Public API


def audit_cache(
    cache_root,
    result_ids=None,
    report_path=None,
    *,
    repair_to=None,
    timeout=600,
    python=None,
    verify_by_id=True,
):
    """Audit a joblib ``Memory`` cache directory without modifying it.

    Parameters
    ----------
    cache_root : str or os.PathLike
        Directory holding the cache.  Either the path originally handed to
        ``Memory(location=...)`` (with its ``joblib`` subdirectory) or the
        store location itself.
    result_ids : str, tuple, or sequence of such, optional
        Restrict the audit to some results.  Each item is either a result id
        (``"<func_id>/<args_id>"``, POSIX separators), a ``(func_id, args_id)``
        tuple, or a shell-style wildcard expression matched against result
        ids.  Filtered-out results are not reported.
    report_path : str or os.PathLike
        Where to write the JSON report.  The report is written atomically and
        read back before the call returns.
    repair_to : str or os.PathLike, optional
        If given, copy healthy results (``output.pkl`` plus complete
        companion files) into this new cache root, along with an index of the
        healthy results, and record the repair in the report.  The original
        cache is never modified.  Corrupt, undetermined and incomplete
        entries are never copied.  The new cache root, its index and the
        report are published together, after all three have been read back;
        on any failure nothing is left behind.
    timeout : float, optional
        Per-result timeout, in seconds, for the independent verification
        process.  A timeout yields an ``undetermined`` entry.
    python : str, optional
        Interpreter used to start the verification worker.  Defaults to the
        running interpreter.
    verify_by_id : bool, optional
        Reload each healthy value through joblib's store backend using its
        original result id and compare fingerprints.  Enabled by default; it
        is what guarantees that the reported healthy values are retrievable
        exactly as a ``Memory`` user would retrieve them.

    Returns
    -------
    report : CacheAuditReport
        An object loaded from the report file, so the returned data is exactly
        what a subsequent process reads from disk.
    """
    if report_path is None:
        raise CacheAuditError("report_path is required")
    if timeout is not None and timeout <= 0:
        raise ValueError("timeout must be positive")
    matchers = _normalize_filter(result_ids)
    started_at = time.time()
    cache_root_path, backend_location, layout = _root_layout(cache_root)

    if repair_to is not None:
        repair_target = os.path.abspath(os.fspath(repair_to))
        if os.path.commonpath([repair_target, backend_location]) == repair_target:
            raise CacheAuditError(
                "repair_to must not be the audited cache or one of its parents"
            )

    discovered = _discover_results(backend_location)
    selected = []
    for result in discovered:
        filter_view = {
            "result_id": result["result_id"],
            "relative_path": result["relative_path"],
            "func_id": result["func_id"],
            "args_id": result["args_id"],
        }
        if not _matches_filter(matchers, filter_view):
            continue
        selected.append(result)

    # A result id can legitimately exist twice when a cache is mid-migration
    # from the legacy (unsharded) to the sharded layout.  Choose which copy to
    # read deterministically and flag the other so the same id is never
    # reported twice with different content.
    by_id = {}
    for result in selected:
        by_id.setdefault(result["result_id"], []).append(result)
    ordered = []
    for result_id in sorted(by_id):
        group = by_id[result_id]
        group.sort(
            key=lambda item: (item["layout"] != "sharded", item["relative_path"])
        )
        ordered.append((group[0], group[1:]))

    entries = []
    for primary, duplicates in ordered:
        entry = _evaluate_result(
            primary,
            backend_location,
            timeout=timeout,
            python=python,
            verify_id=verify_by_id,
        )
        if duplicates:
            entry["duplicate_paths"] = [
                item["relative_path"] for item in duplicates
            ]
            entry["duplicate_layouts"] = [item["layout"] for item in duplicates]
            if entry["category"] == HEALTHY:
                entry["category"] = UNDETERMINED
                entry["reason"] = REASON_DUPLICATE_RESULT
                entry["message"] = (
                    "the same result id exists in several directories: "
                    + ", ".join(
                        [primary["relative_path"]]
                        + [item["relative_path"] for item in duplicates]
                    )
                )
                if REASON_DUPLICATE_RESULT not in entry["problems"]:
                    entry["problems"].append(REASON_DUPLICATE_RESULT)
        entries.append(entry)
    entries.sort(key=lambda item: item["result_id"])

    report = _build_report(
        entries,
        cache_root=cache_root_path,
        backend_location=backend_location,
        layout=layout,
        report_path=report_path,
        started_at=started_at,
    )

    if repair_to is None:
        _atomic_write_json(report_path, report)
        # The report must be complete and reopenable before returning.
        return _verify_report_file(report_path)

    repair_target = os.path.abspath(os.fspath(repair_to))

    def build_final_report(repair_info):
        # A healthy entry whose files changed between the audit and the copy
        # is downgraded: the repaired copy is not an exact snapshot of what
        # was verified.
        skipped = set(repair_info.get("changed_result_ids", []))
        for entry in report["entries"]:
            if entry["category"] == HEALTHY and entry["result_id"] in skipped:
                entry["category"] = UNDETERMINED
                entry["reason"] = REASON_CONTENT_UNSTABLE
                entry["message"] = "result changed between audit and repair copy"
                entry["problems"].append(REASON_CONTENT_UNSTABLE)
        final = _build_report(
            report["entries"],
            cache_root=cache_root_path,
            backend_location=backend_location,
            layout=layout,
            report_path=report_path,
            started_at=started_at,
        )
        final["repair"] = repair_info
        return final

    # The repaired cache, its index and the report are published together:
    # the report is written to a temporary file first, and all three are
    # renamed into place only after they have been read back successfully.
    return _repair_healthy(
        report,
        backend_location,
        repair_target,
        report_path=report_path,
        build_final_report=build_final_report,
    )


# ---------------------------------------------------------------------------
# Repair


def _copy_file(src, dst):
    """Copy ``src`` to ``dst`` in chunks, fsyncing the result."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        while True:
            block = fsrc.read(_COPY_CHUNK)
            if not block:
                break
            fdst.write(block)
        fdst.flush()
        os.fsync(fdst.fileno())


def _repair_healthy(
    report, backend_location, repair_target, *, report_path, build_final_report
):
    """Stage, verify and publish a cache containing only healthy results.

    The new cache root, its index and the audit report are built in temporary
    locations.  Nothing is published unless all three can be read back
    completely.  On any failure the temporary files are removed, so a failed
    repair never leaves a partial result that looks like a successful one.
    """
    entries = report["entries"]
    healthy = [entry for entry in entries if entry["category"] == HEALTHY]

    parent = os.path.dirname(repair_target.rstrip(os.sep)) or "."
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as exc:
        raise CacheRepairError(f"Cannot create {parent!r}: {exc}") from exc
    if os.path.exists(repair_target):
        # Never overwrite a directory we did not create.
        raise CacheRepairError(
            f"Repair destination {repair_target!r} already exists; refusing to "
            "overwrite it"
        )

    staging = tempfile.mkdtemp(
        prefix=os.path.basename(repair_target) + ".partial-", dir=parent
    )
    report_path = os.path.abspath(os.fspath(report_path))
    report_tmp = None
    published = False
    index_published = False
    report_published = False
    changed_result_ids = []
    try:
        location = os.path.join(staging, "joblib")
        os.makedirs(location, exist_ok=True)
        index_entries = []
        copied = 0
        copied_bytes = 0
        for entry in healthy:
            src_dir = entry["directory"]
            rel_dir = entry["relative_path"]
            dst_dir = os.path.join(location, *rel_dir.split("/"))
            func_code_src = os.path.join(
                backend_location, *entry["func_id"].split("/"), "func_code.py"
            )
            sources = (
                ("output.pkl", os.path.join(src_dir, "output.pkl")),
                ("metadata.json", os.path.join(src_dir, "metadata.json")),
                ("func_code.py", func_code_src),
            )
            if not _companions_unchanged(entry, sources):
                # The entry changed after it was verified.  Do not copy a
                # partial mix of old and new bytes; skip it and let the audit
                # report it as unstable.
                changed_result_ids.append(entry["result_id"])
                continue
            try:
                for name, src in sources:
                    dst = (
                        os.path.join(location, *entry["func_id"].split("/"), name)
                        if name == "func_code.py"
                        else os.path.join(dst_dir, name)
                    )
                    _copy_file(src, dst)
                    copied += 1
                    copied_bytes += os.path.getsize(src)
                if not _companions_unchanged(entry, sources):
                    changed_result_ids.append(entry["result_id"])
                    shutil.rmtree(dst_dir, ignore_errors=True)
                    continue
            except OSError:
                # Nothing half-written is kept: the whole staging tree is
                # discarded by the caller-level exception handler.
                raise
            index_entries.append(
                {
                    "result_id": entry["result_id"],
                    "func_id": entry["func_id"],
                    "args_id": entry["args_id"],
                    "relative_path": rel_dir,
                    "compression": entry["compression"],
                    "value_fingerprint": entry["value_fingerprint"],
                    "pickle_digest": entry.get("pickle_digest"),
                    "raw_sha256": entry.get("raw_sha256"),
                    "files": {
                        "output.pkl": os.path.join(rel_dir, "output.pkl"),
                        "metadata.json": os.path.join(rel_dir, "metadata.json"),
                        "func_code.py": os.path.join(
                            entry["func_id"], "func_code.py"
                        ),
                    },
                    "byte_ranges": entry.get("file_byte_ranges", {}),
                }
            )
        info_path = os.path.join(location, "store_backend_info.json")
        with open(info_path, "w", encoding="utf-8") as fh:
            json.dump({"cache_version": 2, "require_update": False}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        _fsync_dir(location)

        index = {
            "schema": AUDIT_SCHEMA,
            "version": AUDIT_VERSION,
            "cache_root": repair_target,
            "source_cache_root": report["cache_root"],
            "source_cache_location": backend_location,
            "created_at": time.time(),
            "entries": index_entries,
        }
        staged_index_path = os.path.join(
            os.path.dirname(staging), os.path.basename(repair_target) + ".index.json"
        )
        _atomic_write_json(staged_index_path, index)

        # --- verify the staged cache before publishing anything ----------
        _verify_staged_cache(
            staging, index, backend_location, report, changed_result_ids
        )

        repair_info = {
            "status": "published",
            "cache_root": repair_target,
            "cache_location": os.path.join(repair_target, "joblib"),
            "index_path": repair_target + ".index.json",
            "report_path": report_path,
            "index_entries": len(index_entries),
            "copied_result_ids": [entry["result_id"] for entry in index_entries],
            "copied_file_count": copied,
            "copied_bytes": copied_bytes,
            "changed_result_ids": changed_result_ids,
            "skipped_result_ids": [
                entry["result_id"]
                for entry in entries
                if entry["category"] != HEALTHY
            ],
        }
        final_report = build_final_report(repair_info)

        # Stage the report next to its final location so the publish is a
        # rename within the same filesystem.
        report_dir = os.path.dirname(report_path) or "."
        os.makedirs(report_dir, exist_ok=True)
        fd, report_tmp = tempfile.mkstemp(
            prefix=os.path.basename(report_path) + ".", suffix=".tmp", dir=report_dir
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(final_report, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        _verify_report_file(report_tmp)

        # Publish all three.  If a later rename fails, the earlier ones are
        # rolled back so the caller never observes a partial result.
        try:
            os.replace(staging, repair_target)
            _fsync_dir(parent)
            published = True
            os.replace(staged_index_path, repair_target + ".index.json")
            _fsync_dir(parent)
            index_published = True
            os.replace(report_tmp, report_path)
            _fsync_dir(report_dir)
            report_published = True
        except BaseException:
            if published:
                shutil.rmtree(repair_target, ignore_errors=True)
                published = False
            if index_published:
                try:
                    os.unlink(repair_target + ".index.json")
                except OSError:
                    pass
                index_published = False
            if report_published:
                try:
                    os.unlink(report_path)
                except OSError:
                    pass
                report_published = False
            raise
        return _verify_report_file(report_path)
    except BaseException:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)
            for leftover in (
                repair_target + ".index.json",
                os.path.join(
                    os.path.dirname(staging),
                    os.path.basename(repair_target) + ".index.json",
                ),
            ):
                try:
                    os.unlink(leftover)
                except OSError:
                    pass
        if not report_published and report_tmp is not None:
            try:
                os.unlink(report_tmp)
            except OSError:
                pass
        raise


def _companions_unchanged(entry, sources):
    """Re-check that verified files still have their audited contents."""
    expected = dict(entry.get("companion_digests") or {})
    expected["output.pkl"] = entry.get("raw_sha256")
    for name, path in sources:
        digest = expected.get(name)
        if digest is None:
            # No digest was recorded (unreadable or partial); the audit would
            # not have marked such an entry healthy.
            return False
        try:
            if _sha256_file(path) != digest:
                return False
        except OSError:
            return False
    return True


def _verify_staged_cache(staging, index, backend_location, report, changed_result_ids):
    """Read back the staged cache; raise if anything is missing or altered."""
    location = os.path.join(staging, "joblib")
    index_entries = index["entries"]
    healthy_ids = set(
        entry["result_id"] for entry in report["entries"] if entry["category"] == HEALTHY
    )
    # Entries skipped because their files changed while being copied are
    # intentionally absent from the index; anything else must be present.
    if len(index_entries) + len(changed_result_ids) != len(healthy_ids):
        raise CacheRepairError("Repair index does not match healthy result count")
    seen = set()
    for entry in index_entries:
        if entry["result_id"] in seen:
            raise CacheRepairError(f"Duplicate repaired result {entry['result_id']!r}")
        seen.add(entry["result_id"])
        if entry["result_id"] not in healthy_ids:
            raise CacheRepairError(
                f"Repair index contains non-healthy result {entry['result_id']!r}"
            )
        output_path = os.path.join(location, *entry["files"]["output.pkl"].split("/"))
        if not os.path.isfile(output_path):
            raise CacheRepairError(f"Missing repaired file {output_path!r}")
        if _sha256_file(output_path) != entry["raw_sha256"]:
            raise CacheRepairError(
                f"Repaired output.pkl for {entry['result_id']!r} changed while copied"
            )
        for name in ("metadata.json", "func_code.py"):
            path = os.path.join(location, *entry["files"][name].split("/"))
            if not os.path.isfile(path):
                raise CacheRepairError(f"Missing repaired file {path!r}")

    # Load every repaired item by its result id in a fresh process.
    for entry in index_entries:
        answer = _run_worker(
            {
                "action": "load_by_id",
                "location": location,
                "call_id": [entry["func_id"], entry["args_id"]],
                "expected_fingerprint": entry["value_fingerprint"],
                "expected_pickle_digest": entry["pickle_digest"],
                "expected_raw_digest": entry.get("raw_sha256"),
            },
            timeout=600,
        )
        if answer.get("status") != "ok" or not answer.get("matches_expected", True):
            raise CacheRepairError(
                f"Repaired result {entry['result_id']!r} could not be reloaded"
            )
    # The index must itself be reopenable as JSON.
    with open(index["cache_root"] + ".index.json", "r", encoding="utf-8") as fh:
        reloaded = json.load(fh)
    if reloaded.get("schema") != AUDIT_SCHEMA:
        raise CacheRepairError("Repair index is not a joblib cache audit index")


def load_audit_report(path):
    """Reopen an audit report from disk (alias of :meth:`CacheAuditReport.load`)."""
    return CacheAuditReport.load(path)


def load_repair_index(path):
    """Reopen a repair index written by :func:`audit_cache`."""
    try:
        with open(os.fspath(path), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        raise ReportLoadError(f"Cannot read repair index {path!r}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != AUDIT_SCHEMA:
        raise ReportLoadError(f"{path!r} is not a joblib cache repair index")
    if not isinstance(data.get("entries"), list):
        raise ReportLoadError("Repair index has no entries list")
    return data
