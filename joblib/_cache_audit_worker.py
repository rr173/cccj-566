"""Out-of-process verification worker for :mod:`joblib.cache_audit`.

The worker is started as a fresh Python process for every audited result so
that (a) a corrupt pickle cannot crash the auditor, (b) the audited value is
reconstructed by a process that shares no state with the caller, and (c) the
auditing process itself never has to materialize a cached value.

Protocol: one JSON object on stdin, one JSON object on stdout.  Only small
summaries and byte ranges cross the process boundary; decoded payload bytes
are consumed in bounded chunks and discarded.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import traceback

from ._cache_audit_io import (
    DecompressionFailure,
    StreamReader,
    compression_from_magic,
)

_HEAD_BYTES = 32


def _exception_info(exc):
    return {
        "type": type(exc).__name__,
        "module": type(exc).__module__,
        "message": str(exc)[:2000],
    }


def _range_or_none(value):
    if value is None:
        return None
    start, end = value
    return {"start": int(start), "end": int(end), "length": int(end - start)}


def _pack_members(members):
    packed = []
    for member in members:
        packed.append(
            {
                "compressed_range": [
                    member["compressed_start"],
                    member["compressed_end"],
                ],
                "decoded_range": [
                    member["decoded_start"],
                    member["decoded_end"],
                ],
            }
        )
    return packed


def _result(status, reason, compression, magic, **extra):
    payload = {
        "status": status,
        "reason": reason,
        "compression": compression,
        "magic": magic,
    }
    payload.update(extra)
    return payload


def _diagnose_error(exc, reader, file_size, decoded_pos_before):
    """Turn an exception raised while consuming the stream into a diagnosis."""
    state = reader.finish_state()
    decoded_pos = reader.decoded_pos
    located = reader.locate(decoded_pos)
    common = {
        "decoded_offset": int(decoded_pos),
        "compressed_offset": int(located[0]),
        "compressed_end": int(located[1]),
        "exceptions": [_exception_info(exc)],
        "stream": {
            "truncated": bool(state["truncated"]),
            "decoded_bytes": int(state["decoded_bytes"]),
            "consumed_decoded_bytes": int(state["consumed_decoded_bytes"]),
            "raw_bytes_read": int(state["raw_bytes_read"]),
            "file_size": int(file_size),
        },
    }
    if isinstance(exc, DecompressionFailure):
        common["compressed_offset"] = int(exc.compressed_offset)
        common["compressed_end"] = int(exc.compressed_end)
        return _result(
            "error", "decompression_checksum_failed", reader.compression, "",
            **common,
        )
    if state["truncated"]:
        common["compressed_offset"] = int(state["raw_bytes_read"])
        common["compressed_end"] = int(file_size)
        return _result(
            "error", "compressed_stream_truncated", reader.compression, "",
            **common,
        )
    # An uncompressed file, or a fully decoded compressed member whose pickle
    # payload stops early.
    at_raw_eof = state["raw_bytes_read"] >= file_size and not state["truncated"]
    truncated_pickle = isinstance(exc, (EOFError, pickle.UnpicklingError)) or (
        "EOF" in str(exc)
    )
    if at_raw_eof and (truncated_pickle or reader.compression != "none"):
        return _result(
            "error", "pickle_truncated", reader.compression, "", **common
        )
    if reader.compression == "none" and decoded_pos >= file_size:
        return _result(
            "error", "pickle_truncated", reader.compression, "", **common
        )
    return _result(
        "error", "pickle_decoding_error", reader.compression, "", **common
    )


def verify_file(path):
    """Structurally verify and reopen one ``output.pkl`` file."""
    from joblib.hashing import hash as joblib_hash
    from joblib.numpy_pickle import NumpyUnpickler

    # Keep memory bounded: arrays are digested while streamed instead of
    # being materialized.  Both this action and ``load_by_id`` apply the same
    # patch, so their fingerprints stay comparable.
    from ._cache_audit_stream import install_streaming_arrays

    install_streaming_arrays()

    try:
        file_size = os.path.getsize(path)
    except OSError as exc:
        return _result("error", "stat_failed", "unknown", "", exceptions=[_exception_info(exc)])

    try:
        with open(path, "rb") as fh:
            head = fh.read(_HEAD_BYTES)
            compression, magic = compression_from_magic(head)
            fh.seek(0)

            base = {
                "file_size": int(file_size),
                "magic_hex": magic,
                "header_range": _range_or_none(
                    (0, min(len(head), file_size))
                ),
            }

            if compression == "empty":
                return _result(
                    "error", "empty_file", "empty", magic,
                    decoded_offset=0, compressed_offset=0, compressed_end=0,
                    **base,
                )
            if compression == "unknown":
                return _result(
                    "error", "unknown_compression_magic", "unknown", magic,
                    decoded_offset=0, compressed_offset=0,
                    compressed_end=min(len(head), file_size),
                    **base,
                )
            if compression in ("lz4", "compat"):
                return _result(
                    "error", "unsupported_compression", compression, magic,
                    decoded_offset=0, compressed_offset=0, compressed_end=0,
                    **base,
                )

            reader = StreamReader(fh, compression, filename=path)
            unpickler = NumpyUnpickler(path, reader, True, mmap_mode=None)
            try:
                value = unpickler.load()
            except BaseException as exc:  # noqa: BLE001 - report, never crash
                diagnosis = _diagnose_error(exc, reader, file_size, 0)
                diagnosis.update(base)
                diagnosis["magic_hex"] = magic
                return diagnosis

            # The pickle ended at an object boundary; anything decoded after
            # it is not part of the value and must not be accepted silently.
            extra = reader.read(1)
            if extra:
                offset = max(reader.decoded_pos - 1, 0)
                located = reader.locate(offset)
                return _result(
                    "error", "pickle_trailing_bytes", compression, magic,
                    decoded_offset=int(offset),
                    compressed_offset=int(located[0]),
                    compressed_end=int(located[1]),
                    extra_bytes_hex=extra.hex(),
                    **base,
                )

            try:
                reader.drain()
            except BaseException as exc:  # noqa: BLE001
                diagnosis = _diagnose_error(exc, reader, file_size, reader.decoded_pos)
                diagnosis.update(base)
                diagnosis["magic_hex"] = magic
                return diagnosis

            state = reader.finish_state()
            if state["truncated"]:
                return _result(
                    "error", "compressed_stream_truncated", compression, magic,
                    decoded_offset=int(state["consumed_decoded_bytes"]),
                    compressed_offset=int(state["raw_bytes_read"]),
                    compressed_end=int(file_size),
                    stream=state,
                    **base,
                )
            if state["trailing_range"] is not None:
                start, end = state["trailing_range"]
                return _result(
                    "error", "compressed_trailing_bytes", compression, magic,
                    decoded_offset=int(state["consumed_decoded_bytes"]),
                    compressed_offset=int(start),
                    compressed_end=int(end),
                    **base,
                )

            try:
                fingerprint = joblib_hash(value)
            finally:
                del value

            members = _pack_members(reader.members)
            payload_range = [
                0,
                int(state["consumed_decoded_bytes"]),
            ]
            return _result(
                "ok", None, compression, magic,
                decoded_size=int(state["decoded_bytes"]),
                pickle_bytes=payload_range,
                file_byte_range=[0, int(file_size)],
                members=members,
                raw_bytes_read=int(state["raw_bytes_read"]),
                value_fingerprint=fingerprint,
                pickle_digest=reader.pickle_digest().hexdigest(),
                raw_sha256=reader.sha_raw.hexdigest(),
                **base,
            )
    except BaseException as exc:  # noqa: BLE001 - the worker must answer
        return _result(
            "error",
            "verification_worker_error",
            "unknown",
            "",
            exceptions=[_exception_info(exc)],
            traceback=traceback.format_exc(limit=8)[:4000],
        )


def load_by_id(
    location,
    call_id,
    expected_fingerprint=None,
    expected_pickle_digest=None,
    expected_raw_digest=None,
):
    """Load a cache item through joblib's own store layout, by result id.

    ``FileSystemStoreBackend.configure`` writes ``store_backend_info.json``
    and ``.gitignore`` into the cache, so it must not be used here: the audit
    is read-only.  Instead the backend is configured without its side effects
    by calling the mixin's ``configure`` through a throw-away instance whose
    ``location`` is set directly, and the item is loaded with joblib's own
    ``load_item`` path resolution.

    The value is loaded through the path joblib itself would use, and its
    fingerprint is compared with the one recorded by :func:`verify_file`.
    The whole file is hashed as well so that a concurrent rewrite of the same
    result is detected instead of being reported as a successful reload.
    """
    import hashlib

    from joblib._store_backends import FileSystemStoreBackend
    from joblib.hashing import hash as joblib_hash

    from ._cache_audit_stream import install_streaming_arrays

    install_streaming_arrays()

    expected_file_digest = expected_raw_digest or expected_pickle_digest
    report = {"status": "ok", "path_fingerprints": {}}

    try:
        call_id = [str(part) for part in call_id]
        backend = FileSystemStoreBackend.__new__(FileSystemStoreBackend)
        backend.location = location
        backend.verbose = 0
        backend.compress = False
        backend.mmap_mode = None
        # ``configure`` would write files into the audited cache and install
        # a bound ``_split_id``; reproduce only the layout decision here.
        if not _uses_sharded_layout(location, call_id):
            backend._split_id = lambda ids: list(ids)
            report["layout"] = "legacy"
        else:
            report["layout"] = "sharded"
        value = backend.load_item(call_id, verbose=0)
        try:
            fingerprint = joblib_hash(value)
        finally:
            del value
        report["value_fingerprint"] = fingerprint
        report["matches_expected"] = (
            expected_fingerprint is None or fingerprint == expected_fingerprint
        )
    except BaseException as exc:  # noqa: BLE001
        return {
            "status": "error",
            "reason": "id_load_failed",
            "exceptions": [_exception_info(exc)],
            "traceback": traceback.format_exc(limit=8)[:4000],
        }

    if expected_file_digest is not None:
        # Check that the file the id resolves to is byte-identical to the one
        # the audit verified, so a concurrent rewrite cannot slip through.
        backend_path = os.path.join(
            backend.location, *backend._split_id(call_id), "output.pkl"
        )
        try:
            with open(backend_path, "rb") as fh:
                digest = hashlib.sha256()
                while True:
                    block = fh.read(1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
        except OSError as exc:
            report["status"] = "error"
            report["reason"] = "id_load_failed"
            report["exceptions"] = [_exception_info(exc)]
            return report
        report["file_sha256"] = digest.hexdigest()
        report["matches_file_digest"] = report["file_sha256"] == expected_file_digest
        report["loaded_path"] = backend_path
    return report


def _uses_sharded_layout(location, call_id):
    """Whether the item for ``call_id`` lives in the sharded cache tree.

    Mirrors ``FileSystemStoreBackend.configure``/``_split_id`` without its
    side effects: a v2 store uses ``<3 hex>/<29 hex>``, a v1 store keeps the
    flat ``<32 hex>`` directory, and a store with no info file is considered
    legacy when the directory already contains result subdirectories.
    ``FileSystemStoreBackend.update_cache_tree`` may have migrated a v1 store
    in place, so the presence of the sharded path is checked as well.
    """
    info_path = os.path.join(location, "store_backend_info.json")
    version = None
    try:
        with open(info_path, "r", encoding="utf-8") as fh:
            version = json.load(fh).get("cache_version")
    except (OSError, ValueError):
        version = None
    if version == 2:
        return True
    if version is None:
        try:
            with os.scandir(location) as entries:
                has_subdir = any(entry.is_dir() for entry in entries)
        except OSError:
            has_subdir = False
        if not has_subdir:
            return True
    args_id = call_id[-1]
    if len(args_id) != 32 or not _is_hex(args_id):
        return False
    sharded = os.path.join(location, *call_id[:-1], args_id[:3], args_id[3:], "output.pkl")
    flat = os.path.join(location, *call_id, "output.pkl")
    if os.path.exists(sharded):
        return True
    if os.path.exists(flat):
        return False
    # Neither path exists: fall back to the version, so the diagnosis is
    # about the missing item rather than the wrong layout.
    return version == 2


def _is_hex(value):
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return True


def _dispatch(request):
    action = request.get("action")
    if action == "verify_file":
        return verify_file(request["path"])
    if action == "load_by_id":
        return load_by_id(
            request["location"],
            request["call_id"],
            request.get("expected_fingerprint"),
            request.get("expected_pickle_digest"),
            request.get("expected_raw_digest"),
        )
    return {
        "status": "error",
        "reason": "unknown_action",
        "message": repr(action),
    }


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="joblib cache audit worker")
    parser.add_argument("--request-json", default=None)
    parser.add_argument("--request-stdin", action="store_true")
    args = parser.parse_args(argv)
    if args.request_json is not None:
        request = json.loads(args.request_json)
    elif args.request_stdin:
        request = json.loads(sys.stdin.read())
    else:
        raise SystemExit("worker needs --request-json or --request-stdin")
    response = _dispatch(request)
    sys.stdout.write(json.dumps(response))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":  # pragma: no cover
    # The parent passes the request as a command-line argument so that the
    # worker works even when invoked through ``python -c``.
    sys.exit(main())
