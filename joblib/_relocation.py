"""Workspace identity and online cache relocation helpers.

This module is an implementation detail of :class:`joblib.Memory`'s optional
online relocation (``Memory.relocate``) support.

A *workspace* is one logical cache: the set of results a given ``Memory``
location owns.  Two workspaces may be hosted on the same physical disk (or on
two disks) and may cache functions with the exact same name and arguments yet
store different values, so a workspace must be identified independently from
the directory that currently hosts it.

Every store root carries a small piece of JSON metadata in
``store_backend_info.json``.  On top of the layout information already used by
``FileSystemStoreBackend`` this module stores:

``workspace_id``
    A random identifier created the first time the store is opened.  It never
    changes, even when the cache is copied or moved.

``generation``
    A counter incremented by ``Memory.clear()``.  References recorded for an
    older generation are explicitly invalidated, even if the same arguments
    are computed again later.

``relocated_to``
    Absolute path of the store that succeeded this one, published atomically
    when a relocation happens.  Any process that still resolves the old
    location follows it.

``relocated_from`` / ``relocation_id``
    Bookkeeping written on the destination store so that a brand new process
    that only sees the new disk knows it is hosting a relocated workspace.

Relocation also publishes a tiny record in a process-independent registry so
that long-running clients which lose access to the old disk can still find the
new one.  The registry is a directory of ``<workspace_id>.json`` files; its
location defaults to a directory in the system temporary directory and can be
overridden with the ``JOBLIB_WORKSPACE_REGISTRY`` environment variable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager

STORE_INFO_NAME = "store_backend_info.json"
WORKSPACE_DIR = "__joblib_workspace__"
WORKSPACE_SCHEMA = "joblib-workspace"
WORKSPACE_KEYS = (
    "workspace_id",
    "generation",
    "relocated_to",
    "relocated_from",
    "relocation_id",
)

# Temporary files are named ``<name>.<32 hex>-<pid>-<thread id>`` by the store
# backend.  They must never be copied: the in-flight writer will rename them
# on the destination itself once it has followed the relocation.
_TEMP_NAME_RE = re.compile(r"\.[0-9a-f]{32}-\d+-\d+$")

_REGISTRY_ENV = "JOBLIB_WORKSPACE_REGISTRY"


# ---------------------------------------------------------------------------
# Small filesystem helpers


def _atomic_write_json(path, payload):
    """Write ``payload`` as JSON to ``path`` without exposing partial data."""
    directory = os.path.dirname(path) or "."
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(
        prefix=os.path.basename(path) + ".", suffix=".tmp", dir=directory
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _workspace_key(workspace_id):
    return hashlib.sha256(("joblib-workspace:" + workspace_id).encode()).hexdigest()


def workspace_scope(workspace_id):
    """Return ``*segments`` that isolate the results of a workspace.

    The store root carries a single metadata file describing *one* workspace
    (the one that owns the directory).  A second workspace can still be
    relocated into that same directory; its results are then stored under a
    deterministic, workspace-specific prefix so that identical function and
    argument identifiers never cross-contaminate.  The owning workspace keeps
    using the plain layout.
    """
    if not workspace_id:
        return ()
    return (WORKSPACE_DIR, _workspace_key(workspace_id))


def read_store_info(location):
    """Return the metadata dict stored in ``location`` (or ``None``)."""
    if not location:
        return None
    return _read_json(os.path.join(location, STORE_INFO_NAME))


def write_store_info(location, info):
    """Atomically publish ``info`` as the store metadata of ``location``."""
    write = dict(info)
    write.setdefault("schema", WORKSPACE_SCHEMA)
    _atomic_write_json(os.path.join(location, STORE_INFO_NAME), write)


def is_temp_name(name):
    return bool(_TEMP_NAME_RE.search(name))


# ---------------------------------------------------------------------------
# Process-independent workspace registry


def registry_dir():
    override = os.environ.get(_REGISTRY_ENV)
    if override:
        return os.path.abspath(override)
    getuid = getattr(os, "getuid", None)
    suffix = str(getuid()) if getuid is not None else "default"
    return os.path.join(tempfile.gettempdir(), "joblib-workspace-registry-" + suffix)


def _registry_path(workspace_id):
    return os.path.join(registry_dir(), workspace_id + ".json")


def registry_remember(workspace_id, location, generation=None, previous=None):
    """Record that ``workspace_id`` currently lives in ``location``.

    ``previous`` lists locations that hosted the workspace before, so that a
    process started with an old (possibly removed) path can still find the
    workspace.
    """
    if not workspace_id or not location:
        return
    location = os.path.abspath(location)
    previous_locations = []
    existing = _read_json(_registry_path(workspace_id)) or {}
    for candidate in list(existing.get("previous_locations") or []) + list(
        previous or []
    ):
        if not candidate:
            continue
        candidate = os.path.abspath(candidate)
        if candidate != location and candidate not in previous_locations:
            previous_locations.append(candidate)
    payload = {
        "workspace_id": workspace_id,
        "location": location,
        "generation": generation,
        "previous_locations": previous_locations,
        "updated_at": time.time(),
    }
    try:
        _atomic_write_json(_registry_path(workspace_id), payload)
    except OSError:
        # The registry is a best-effort control plane: a read-only temporary
        # directory must not prevent caching from working.
        pass


def registry_lookup(workspace_id):
    """Return the last known location of ``workspace_id`` or ``None``."""
    if not workspace_id:
        return None
    data = _read_json(_registry_path(workspace_id))
    if data is None:
        return None
    location = data.get("location")
    if not location or not os.path.isdir(location):
        return None
    return location


def registry_lookup_by_location(location):
    """Return the newest workspace known to live at ``location``.

    The match is on the workspace's current location or on any of the
    locations it previously occupied.  Returns ``(workspace_id, location)``
    or ``None``.
    """
    if not location:
        return None
    location = os.path.abspath(os.fspath(location))
    directory = registry_dir()
    try:
        names = os.listdir(directory)
    except OSError:
        return None
    best = None
    for name in names:
        if not name.endswith(".json"):
            continue
        data = _read_json(os.path.join(directory, name))
        if not data:
            continue
        current = data.get("location")
        previous = data.get("previous_locations") or []
        if current != location and location not in previous:
            continue
        if not current or not os.path.isdir(current):
            continue
        key = data.get("updated_at") or 0
        if best is None or key > best[0]:
            best = (key, data.get("workspace_id"), current)
    if best is None:
        return None
    return best[1], best[2]


# ---------------------------------------------------------------------------
# Workspace metadata management
# ---------------------------------------------------------------------------


def ensure_workspace_info(info, workspace_id=None):
    """Complete ``info`` with the workspace fields, returning a new dict.

    ``info`` may be ``None`` for a brand-new store.  Missing fields are
    filled in deterministically: the workspace id is generated once and the
    generation starts at zero.
    """
    info = dict(info or {})
    info.setdefault("cache_version", 2)
    info.setdefault("require_update", False)
    if not info.get("workspace_id"):
        info["workspace_id"] = workspace_id or uuid.uuid4().hex
    if not isinstance(info.get("generation"), int):
        info["generation"] = 0
    return info


# ---------------------------------------------------------------------------
# Inter-process locking


try:  # pragma: no cover - platform dependent
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None


@contextmanager
def store_lock(location):
    """Advisory exclusive lock on a store directory.

    The lock is taken on the directory file descriptor itself, which avoids
    creating any additional file inside the store (and therefore leaves the
    on-disk layout, including the number of files a caller can observe,
    unchanged).  When the platform does not support ``flock`` this is a no-op.
    """
    fd = None
    try:
        if fcntl is not None and location and os.path.isdir(location):
            try:
                fd = os.open(location, os.O_RDONLY)
                fcntl.flock(fd, fcntl.LOCK_EX)
            except OSError:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    fd = None
        yield
    finally:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass


@contextmanager
def multi_store_lock(locations):
    """Lock several stores in a canonical order to avoid deadlocks."""
    unique = []
    seen = set()
    for location in locations:
        if not location:
            continue
        key = os.path.abspath(location)
        if key in seen:
            continue
        seen.add(key)
        unique.append(location)
    unique.sort(key=os.path.abspath)
    with _nested_locks(unique):
        yield


@contextmanager
def _nested_locks(locations):
    if not locations:
        yield
        return
    with store_lock(locations[0]):
        with _nested_locks(locations[1:]):
            yield


# ---------------------------------------------------------------------------
# Copy helper used by relocation


def copy_tree(src, dst):
    """Copy every user-visible file from ``src`` to ``dst``.

    Existing destination files are never overwritten: a writer that already
    followed the relocation may have produced a newer value.  Temporary files
    are skipped because their writer will rename them on the destination
    itself.

    Returns the list of relative paths that were copied.
    """
    copied = []
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames.sort()
        rel = os.path.relpath(dirpath, src)
        target_dir = dst if rel == "." else os.path.join(dst, rel)
        try:
            os.makedirs(target_dir, exist_ok=True)
        except OSError:
            pass
        for filename in sorted(filenames):
            if filename == STORE_INFO_NAME or is_temp_name(filename):
                continue
            source = os.path.join(dirpath, filename)
            target = os.path.join(target_dir, filename)
            if os.path.exists(target):
                continue
            try:
                _copy_file(source, target)
            except OSError:
                # The file may have disappeared concurrently; a later pass
                # (or the writer itself) will take care of it.
                continue
            copied.append(
                os.path.normpath(os.path.join(rel, filename)).replace(os.sep, "/")
            )
    return copied


def move_files_into_prefix(location, prefix, relative_paths):
    """Move copied files under the workspace ``prefix`` of ``location``.

    ``relative_paths`` are POSIX-style paths relative to ``location``, as
    returned by :func:`copy_tree`.
    """
    for relative in relative_paths:
        parts = relative.split("/")
        source = os.path.join(location, *parts)
        if not os.path.isfile(source):
            continue
        target = os.path.join(location, *prefix, *parts)
        if os.path.exists(target):
            # A concurrent writer already placed a newer value there.
            try:
                os.unlink(source)
            except OSError:
                pass
            continue
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.replace(source, target)
        except OSError:
            pass


def _copy_file(src, dst):
    fd, tmp = tempfile.mkstemp(
        prefix=os.path.basename(dst) + ".", suffix=".tmp", dir=os.path.dirname(dst)
    )
    try:
        with os.fdopen(fd, "wb") as fdst, open(src, "rb") as fsrc:
            shutil.copyfileobj(fsrc, fdst, 1024 * 1024)
            fdst.flush()
            os.fsync(fdst.fileno())
        # Another relocation may have copied the same item concurrently.
        if not os.path.exists(dst):
            os.replace(tmp, dst)
            tmp = None
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
