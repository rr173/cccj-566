"""Storage providers backends for Memory caching."""

import collections
import datetime
import json
import operator
import os
import os.path
import shutil
import threading
import time
import types
import uuid
import warnings
import weakref
from abc import ABCMeta, abstractmethod
from pickle import PicklingError

from . import _relocation, numpy_pickle
from .backports import concurrency_safe_rename
from .disk import memstr_to_bytes, mkdirp, rm_subdirs
from .logger import format_time

CacheItemInfo = collections.namedtuple("CacheItemInfo", "path size last_access")

# Runtime-only relocation state of a store backend, keyed by the backend
# object.  Keeping it out of the instance ``__dict__`` makes sure that
# pickling and the equality checks performed by callers (and joblib's own
# tests) are not affected by online relocation bookkeeping.
_BACKEND_RUNTIME = weakref.WeakKeyDictionary()

# ``Memory`` objects that use a given backend, so that a relocation performed
# through one of them is reflected on all of them in the same process.
_MEMORIES = weakref.WeakKeyDictionary()


def _read_store_info_safe(location):
    try:
        return _relocation.read_store_info(location)
    except Exception:  # pragma: no cover - defensive
        return None


def _ensure_store_workspace_info(location, info):
    """Add the workspace fields to ``info`` and persist them if needed.

    A brand-new store gets a fresh workspace id and generation 0.  When the
    store was relocated *into*, it may already carry a workspace id; that id
    is preserved so that a process which only sees the new disk resolves the
    same workspace as the process that performed the relocation.
    """
    info = _relocation.ensure_workspace_info(info)
    on_disk = _relocation.read_store_info(location)
    if on_disk is not None and all(
        on_disk.get(key) == info.get(key) for key in _relocation.WORKSPACE_KEYS
    ):
        return info, False
    # Another workspace may already be hosted here (for instance when a
    # relocation targets a disk that holds other caches).  Its workspace
    # identity is stored in the info file of *its* store, so a store that
    # already has an id keeps it; a fresh directory gets a new one.
    try:
        _relocation.write_store_info(location, info)
    except OSError:
        pass
    if info.get("workspace_id"):
        _relocation.registry_remember(
            info["workspace_id"], location, info.get("generation")
        )
    return info, True


class CacheWarning(Warning):
    """Warning to capture dump failures except for PicklingError."""

    pass


class StoreBackendBase(metaclass=ABCMeta):
    """Helper Abstract Base Class which defines all methods that
    a StorageBackend must implement."""

    location = None

    @abstractmethod
    def _open_item(self, f, mode):
        """Opens an item on the store and return a file-like object.

        This method is private and only used by the StoreBackendMixin object.

        Parameters
        ----------
        f: a file-like object
            The file-like object where an item is stored and retrieved
        mode: string, optional
            the mode in which the file-like object is opened allowed valued are
            'rb', 'wb'

        Returns
        -------
        a file-like object
        """

    @abstractmethod
    def _item_exists(self, location):
        """Checks if an item location exists in the store.

        This method is private and only used by the StoreBackendMixin object.

        Parameters
        ----------
        location: string
            The location of an item. On a filesystem, this corresponds to the
            absolute path, including the filename, of a file.

        Returns
        -------
        True if the item exists, False otherwise
        """

    @abstractmethod
    def _unlink_item(self, location):
        """Unlink an item from the store.

        This method is private and only used by the StoreBackendMixin object.

        Parameters
        ----------
        location: string
            The location of an item. On a filesystem, this corresponds to the
            absolute path, including the filename, of a file.
        """

    @abstractmethod
    def _move_item(self, src, dst):
        """Moves an item from src to dst in the store.

        This method is private and only used by the StoreBackendMixin object.

        Parameters
        ----------
        src: string
            The source location of an item
        dst: string
            The destination location of an item
        """

    @abstractmethod
    def create_location(self, location):
        """Creates a location on the store.

        Parameters
        ----------
        location: string
            The location in the store. On a filesystem, this corresponds to a
            directory.
        """

    @abstractmethod
    def clear_location(self, location):
        """Clears a location on the store.

        Parameters
        ----------
        location: string
            The location in the store. On a filesystem, this corresponds to a
            directory or a filename absolute path
        """

    @abstractmethod
    def get_items(self):
        """Returns the whole list of items available in the store.

        Returns
        -------
        The list of items identified by their ids (e.g filename in a
        filesystem).
        """

    @abstractmethod
    def configure(self, location, verbose=0, backend_options=dict()):
        """Configures the store.

        Parameters
        ----------
        location: string
            The base location used by the store. On a filesystem, this
            corresponds to a directory.
        verbose: int
            The level of verbosity of the store
        backend_options: dict
            Contains a dictionary of named parameters used to configure the
            store backend.
        """


class StoreBackendMixin(object):
    """Class providing all logic for managing the store in a generic way.

    The StoreBackend subclass has to implement 3 methods: create_location,
    clear_location and configure. The StoreBackend also has to provide
    a private _open_item, _item_exists, _unlink_item and _move_item methods.
    The _open_item method has to have the same signature as the builtin open
    and return a file-like object.
    """

    # ------------------------------------------------------------------
    # Online relocation support
    # ------------------------------------------------------------------

    def _runtime(self):
        """Return the mutable runtime state of this backend (creating it)."""
        try:
            state = _BACKEND_RUNTIME[self]
        except KeyError:
            state = _BACKEND_RUNTIME[self] = {}
        return state

    def _refresh_workspace(self, force=False):
        """Follow a relocation published by another process, if any.

        A cheap ``stat`` of the store metadata means this is affordable on
        every read.  Once a relocation has been followed, the redirection may
        itself be relocated later, so the check keeps running (it only stats
        the current metadata file).
        """
        location = self.location
        if not location:
            return
        state = _BACKEND_RUNTIME.get(self)
        try:
            st = os.stat(os.path.join(location, "store_backend_info.json"))
            signature = (st.st_ino, st.st_size, st.st_mtime_ns)
        except OSError:
            signature = None
        if state is not None and signature == state.get("info_signature") and not force:
            return
        if state is None:
            state = self._runtime()
        state["info_signature"] = signature
        info = _read_store_info_safe(location)
        relocated = None
        relocation_workspace = None
        if info is not None:
            target = info.get("relocated_to")
            if target and os.path.isdir(target):
                relocated = target
                relocation_workspace = info.get("workspace_id")
        if relocated is None and signature is None:
            # The store is gone.  Ask the workspace registry where it lives.
            workspace_id = state.get("workspace_id")
            if workspace_id is None and info is not None:
                workspace_id = info.get("workspace_id")
            if workspace_id is not None:
                relocated = _relocation.registry_lookup(workspace_id)
                relocation_workspace = workspace_id
        if relocated is not None and os.path.abspath(relocated) != os.path.abspath(
            location
        ):
            self._adopt_location(relocated, workspace_id=relocation_workspace)
        self._refresh_scope()

    def _refresh_scope(self):
        """Decide whether this backend must write into a workspace prefix.

        A store directory is owned by one workspace (the one described by its
        metadata file).  A workspace relocated *into* a directory owned by a
        different workspace keeps its results in a workspace-specific prefix
        so that identical function/argument ids never collide.
        """
        state = _BACKEND_RUNTIME.get(self)
        if state is None:
            return
        info = _read_store_info_safe(self.location)
        owner = info.get("workspace_id") if info else None
        workspace_id = state.get("workspace_id")
        if owner is not None and workspace_id is not None and owner != workspace_id:
            if state.get("relocated") or state.get("foreign"):
                # This backend represents a workspace that was relocated into
                # a store owned by another workspace: keep its files under a
                # prefix so identical ids never collide.
                state["scope_workspace_id"] = workspace_id
                state["scope_prefix"] = _relocation.workspace_scope(workspace_id)
                return
            # The metadata file was (re)initialised by a peer: adopt the
            # persisted identity rather than treating the store as foreign.
            state["workspace_id"] = owner
            workspace_id = owner
        state["scope_workspace_id"] = owner or workspace_id
        state["scope_prefix"] = ()

    def _prepare_read(self):
        self._refresh_workspace()

    def _adopt_location(self, location, workspace_id=None):
        """Continue operating in ``location`` (after a relocation)."""
        state = self._runtime()
        info = _read_store_info_safe(location) or {}
        state["relocated"] = True
        if workspace_id:
            state["workspace_id"] = workspace_id
        elif info.get("workspace_id") and not state.get("workspace_id"):
            state["workspace_id"] = info["workspace_id"]
        if "generation" not in state or workspace_id:
            state["generation"] = info.get("generation", state.get("generation", 0))
        self.location = location
        if getattr(self, "configured_location", None) is not None:
            self.configured_location = location
        self._refresh_scope()

    def _record_relocation(self, info, target, was_location):
        state = self._runtime()
        state["relocated"] = True
        if info.get("workspace_id"):
            state["workspace_id"] = info["workspace_id"]
        state["generation"] = info.get("generation", state.get("generation", 0))
        _relocation.registry_remember(
            state.get("workspace_id"),
            target,
            state.get("generation"),
            previous=[was_location],
        )
        self.location = target
        if getattr(self, "configured_location", None) is not None:
            self.configured_location = target
        self._refresh_scope()

    def _ensure_scope_info(self):
        """Make sure the metadata of a hosted workspace's scope exists."""
        state = _BACKEND_RUNTIME.get(self)
        if not state or not state.get("scope_prefix"):
            return None
        scope_dir = os.path.join(self.location, *state["scope_prefix"])
        info = _read_store_info_safe(scope_dir)
        if info is None:
            info = _relocation.ensure_workspace_info(
                None, workspace_id=state.get("workspace_id")
            )
            info["generation"] = state.get("generation", 0)
            try:
                _relocation.write_store_info(scope_dir, info)
            except OSError:
                return None
        return scope_dir

    def _write_item_paths(self, call_id):
        """Return the directory to write ``call_id`` into.

        The directory is resolved *after* a possible relocation so that a
        long computation which finishes once the old disk is gone writes into
        the new store.  The base store location used to build the path is
        remembered so that a relocation occurring in the middle of the write
        can be compensated by :meth:`_concurrency_safe_write`.
        """
        self._refresh_workspace()
        location = self.location
        self._runtime()["write_location"] = location
        self._ensure_scope_info()
        if getattr(self, "configured_location", None) is not None:
            self.configured_location = location
        return os.path.join(location, *call_id)

    def _workspace_prefix(self):
        state = _BACKEND_RUNTIME.get(self)
        if state is None:
            return ()
        return state.get("scope_prefix") or ()

    def _scoped(self, call_id):
        prefix = self._workspace_prefix()
        if not prefix:
            return call_id
        return tuple(prefix) + tuple(call_id)

    def load_item(self, call_id, verbose=1, timestamp=None, metadata=None):
        """Load an item from the store given its id as a list of str."""
        self._prepare_read()
        call_id = self._scoped(call_id)
        full_path = os.path.join(self.location, *call_id)

        if verbose > 1:
            ts_string = (
                "{: <16}".format(format_time(time.time() - timestamp))
                if timestamp is not None
                else ""
            )
            signature = os.path.basename(call_id[0])
            if metadata is not None and "input_args" in metadata:
                kwargs = ", ".join(
                    "{}={}".format(*item) for item in metadata["input_args"].items()
                )
                signature += "({})".format(kwargs)
            msg = "[Memory]{}: Loading {}".format(ts_string, signature)
            if verbose < 10:
                print("{0}...".format(msg))
            else:
                print("{0} from {1}".format(msg, full_path))

        mmap_mode = None if not hasattr(self, "mmap_mode") else self.mmap_mode

        filename = os.path.join(full_path, "output.pkl")
        if not self._item_exists(filename):
            raise KeyError(
                "Non-existing item (may have been "
                "cleared).\nFile %s does not exist" % filename
            )

        # file-like object cannot be used when mmap_mode is set
        if mmap_mode is None:
            with self._open_item(filename, "rb") as f:
                item = numpy_pickle.load(f)
        else:
            item = numpy_pickle.load(filename, mmap_mode=mmap_mode)
        return item

    def dump_item(self, call_id, item, verbose=1):
        """Dump an item in the store at the id given as a list of str."""
        try:
            call_id = self._scoped(call_id)
            item_path = self._write_item_paths(call_id)
            if not self._item_exists(item_path):
                self.create_location(item_path)
            filename = os.path.join(item_path, "output.pkl")
            if verbose > 10:
                print("Persisting in %s" % item_path)

            def write_func(to_write, dest_filename):
                with self._open_item(dest_filename, "wb") as f:
                    try:
                        numpy_pickle.dump(to_write, f, compress=self.compress)
                    except PicklingError as e:
                        # TODO(1.5) turn into error
                        warnings.warn(
                            "Unable to cache to disk: failed to pickle "
                            "output. In version 1.5 this will raise an "
                            f"exception. Exception: {e}.",
                            FutureWarning,
                        )

            self._concurrency_safe_write(item, filename, write_func)
        except Exception as e:  # noqa: E722
            warnings.warn(
                "Unable to cache to disk. Possibly a race condition in the "
                f"creation of the directory. Exception: {e}.",
                CacheWarning,
            )

    def clear_item(self, call_id):
        """Clear the item at the id, given as a list of str."""
        self._prepare_read()
        item_path = os.path.join(self.location, *self._scoped(call_id))
        if self._item_exists(item_path):
            self.clear_location(item_path)

    def contains_item(self, call_id):
        """Check if there is an item at the id, given as a list of str."""
        self._prepare_read()
        item_path = os.path.join(self.location, *self._scoped(call_id))
        filename = os.path.join(item_path, "output.pkl")

        return self._item_exists(filename)

    def get_item_info(self, call_id):
        """Return information about item."""
        self._prepare_read()
        return {"location": os.path.join(self.location, *self._scoped(call_id))}

    def get_metadata(self, call_id):
        """Return actual metadata of an item."""
        self._prepare_read()
        try:
            item_path = os.path.join(self.location, *self._scoped(call_id))
            filename = os.path.join(item_path, "metadata.json")
            with self._open_item(filename, "rb") as f:
                return json.loads(f.read().decode("utf-8"))
        except:  # noqa: E722
            return {}

    def store_metadata(self, call_id, metadata):
        """Store metadata of a computation."""
        try:
            item_path = self._write_item_paths(self._scoped(call_id))
            self.create_location(item_path)
            filename = os.path.join(item_path, "metadata.json")

            def write_func(to_write, dest_filename):
                with self._open_item(dest_filename, "wb") as f:
                    f.write(json.dumps(to_write).encode("utf-8"))

            self._concurrency_safe_write(metadata, filename, write_func)
        except:  # noqa: E722
            pass

    def contains_path(self, call_id):
        """Check cached function is available in store."""
        self._prepare_read()
        func_path = os.path.join(self.location, *self._scoped(call_id))
        return self._item_exists(func_path)

    def clear_path(self, call_id):
        """Clear all items with a common path in the store."""
        self._prepare_read()
        func_path = os.path.join(self.location, *self._scoped(call_id))
        if self._item_exists(func_path):
            self.clear_location(func_path)

    def store_cached_func_code(self, call_id, func_code=None):
        """Store the code of the cached function."""
        self._prepare_read()
        func_path = os.path.join(self.location, *self._scoped(call_id))
        if not self._item_exists(func_path):
            self.create_location(func_path)

        if func_code is not None:
            filename = os.path.join(func_path, "func_code.py")

            def write_func(to_write, dest_filename):
                with self._open_item(dest_filename, "wb") as f:
                    f.write(to_write.encode("utf-8"))

            # Written in place, another process could read it half-written and
            # take that for a changed function, wiping the cache (#1694)
            self._concurrency_safe_write(func_code, filename, write_func)

    def get_cached_func_code(self, call_id):
        """Store the code of the cached function."""
        self._prepare_read()
        filename = os.path.join(self.location, *self._scoped(call_id), "func_code.py")
        try:
            with self._open_item(filename, "rb") as f:
                return f.read().decode("utf-8")
        except:  # noqa: E722
            raise

    def get_cached_func_info(self, call_id):
        """Return information related to the cached function if it exists."""
        self._prepare_read()
        return {"location": os.path.join(self.location, *self._scoped(call_id))}

    def clear(self):
        """Clear the whole store content."""
        self._prepare_read()
        prefix = self._workspace_prefix()
        if prefix:
            # The store is shared with the workspace that owns the directory:
            # only this workspace's results may be removed.
            self.clear_location(os.path.join(self.location, *prefix))
            return
        # When the directory is shared with workspaces relocated into it,
        # their results live under ``__joblib_workspace__`` and must survive
        # a clear of the owner's cache.
        try:
            names = os.listdir(self.location)
        except OSError:
            return
        for name in names:
            if name in (_relocation.STORE_INFO_NAME, _relocation.WORKSPACE_DIR):
                continue
            path = os.path.join(self.location, name)
            if os.path.isdir(path):
                self.clear_location(path)

    def enforce_store_limits(self, bytes_limit, items_limit=None, age_limit=None):
        """
        Remove the store's oldest files to enforce item, byte, and age limits.
        """
        items_to_delete = self._get_items_to_delete(bytes_limit, items_limit, age_limit)

        for item in items_to_delete:
            if self.verbose > 10:
                print("Deleting item {0}".format(item))
            try:
                self.clear_location(item.path)
            except OSError:
                # Even with ignore_errors=True shutil.rmtree can raise OSError
                # with:
                # [Errno 116] Stale file handle if another process has deleted
                # the folder already.
                pass

    def _get_items_to_delete(self, bytes_limit, items_limit=None, age_limit=None):
        """
        Get items to delete to keep the store under size, file, & age limits.
        """
        if isinstance(bytes_limit, str):
            bytes_limit = memstr_to_bytes(bytes_limit)

        items = self.get_items()
        if not items:
            return []

        size = sum(item.size for item in items)

        if bytes_limit is not None:
            to_delete_size = size - bytes_limit
        else:
            to_delete_size = 0

        if items_limit is not None:
            to_delete_items = len(items) - items_limit
        else:
            to_delete_items = 0

        if age_limit is not None:
            older_item = min(item.last_access for item in items)
            if age_limit.total_seconds() < 0:
                raise ValueError("age_limit has to be a positive timedelta")
            deadline = datetime.datetime.now() - age_limit
        else:
            deadline = None

        if (
            to_delete_size <= 0
            and to_delete_items <= 0
            and (deadline is None or older_item > deadline)
        ):
            return []

        # We want to delete first the cache items that were accessed a
        # long time ago
        items.sort(key=operator.attrgetter("last_access"))

        items_to_delete = []
        size_so_far = 0
        items_so_far = 0

        for item in items:
            if (
                (size_so_far >= to_delete_size)
                and items_so_far >= to_delete_items
                and (deadline is None or deadline < item.last_access)
            ):
                break

            items_to_delete.append(item)
            size_so_far += item.size
            items_so_far += 1

        return items_to_delete

    def _concurrency_safe_write(self, to_write, filename, write_func):
        """Writes an object into a file in a concurrency-safe way."""

        # Temporary name is composed of UUID, process_id and thread_id to avoid
        # collisions due to concurrent write.
        # UUID is unique across nodes and time and help avoid collisions, even if
        # the cache folder is shared by several Python processes with the same pid and
        # thread id on different nodes of a cluster for instance.
        thread_id = id(threading.current_thread())
        temporary_filename = f"{filename}.{uuid.uuid4().hex}-{os.getpid()}-{thread_id}"

        try:
            write_func(to_write, temporary_filename)
        except BaseException:
            if self._item_exists(temporary_filename):
                self._unlink_item(temporary_filename)
            raise
        else:
            previous = self.location
            try:
                self._move_item(temporary_filename, filename)
            except OSError:
                # The store may have been relocated while the temporary file
                # was being written.  Follow the relocation and retry the
                # rename there so that a long computation started before the
                # swap still persists its result.
                self._retry_write_after_relocation(
                    to_write, write_func, temporary_filename, filename
                )
            else:
                self._publish_after_relocation(filename, previous)

    def _publish_after_relocation(self, filename, previous):
        """Make a just-written file visible if the store moved meanwhile.

        A writer can resolve the store location a moment before a relocation
        publishes its redirection.  The file it just wrote would then only
        exist on the old disk.  Checking for the redirection once the write
        completed (and copying the file to the new store) closes that race
        without blocking the hot path: the check is a single ``stat``.
        """
        self._refresh_workspace()
        if self.location == previous:
            return
        target = self._remap_path(filename, previous)
        if os.path.exists(target):
            return
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(filename, "rb") as src, open(target + ".relocated", "wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            os.replace(target + ".relocated", target)
        except OSError:
            pass

    def _retry_write_after_relocation(
        self, to_write, write_func, temporary_filename, filename
    ):
        previous = self._runtime().get("write_location")
        self._refresh_workspace(force=True)
        if not previous or self.location == previous:
            raise
        retry_tmp = self._remap_path(temporary_filename, previous)
        if os.path.exists(retry_tmp):
            self._move_item(retry_tmp, self._remap_path(filename, previous))
            return
        # The temporary file was on the disk that went away or the rename
        # target directory disappeared with it.  Write the item again in the
        # current store.
        item_path = os.path.dirname(self._remap_path(filename, previous))
        if item_path and not os.path.isdir(item_path):
            self.create_location(item_path)
        new_tmp = self._remap_path(temporary_filename, previous)
        write_func(to_write, new_tmp)
        self._move_item(new_tmp, self._remap_path(filename, previous))

    def _remap_path(self, path, old_location):
        """Translate a path built under ``old_location`` to the store root.

        When the workspace is hosted side by side with the owner of the new
        store, the relative path also gains the workspace prefix: the file
        was about to be written at the flat location, which belongs to the
        other workspace.
        """
        if not old_location or not path:
            return path
        relative = os.path.relpath(path, old_location)
        if relative.startswith(os.pardir):
            return path
        prefix = self._workspace_prefix()
        if prefix and not relative.startswith(_relocation.WORKSPACE_DIR + os.sep):
            relative = os.path.join(*prefix, relative)
        return os.path.join(self.location, relative)

    def __repr__(self):
        """Printable representation of the store location."""
        return '{class_name}(location="{location}")'.format(
            class_name=self.__class__.__name__, location=self.location
        )


def _check_hex(s, length):
    if len(s) != length:
        return False
    try:
        if length % 2 == 1:
            # bytes.fromhex waits for pair sequences
            s += "0"
        bytes.fromhex(s)
        return True
    except ValueError:
        return False


def _old_split_id(self, call_id):
    info_path = os.path.join(self.location, "store_backend_info.json")
    try:
        with open(info_path, "rb") as file:
            info = json.loads(file.read().decode("utf-8"))
        if info["cache_version"] == 2:
            self._split_id = types.MethodType(FileSystemStoreBackend._split_id, self)
            return self._split_id(call_id)
    except OSError:
        pass
    return call_id


def _reconstructStoreBackend(cls, location, verbose, compress, mmap_mode):
    obj = cls.__new__(cls)
    obj.configure(location, verbose, dict(compress=compress, mmap_mode=mmap_mode))
    return obj


def _replace_cache_dir(old_dir, new_dir):
    """
    Move an old cache directory to a newer one depending on
    the last modification time of output.pkl
    """
    old_item = os.path.join(old_dir, "output.pkl")
    try:
        old_mtime = os.path.getmtime(old_item)
    except OSError:
        # "output.pkl" does not exist, so we don't replace
        shutil.rmtree(old_dir)
        return
    new_item = os.path.join(new_dir, "output.pkl")
    try:
        new_mtime = os.path.getmtime(new_item)
    except OSError:
        new_mtime = -1
    if new_mtime < old_mtime:
        # replace
        shutil.rmtree(new_dir)
        os.replace(old_dir, new_dir)
    else:
        # don't replace
        shutil.rmtree(old_dir)


def _split_decorator(cls):
    """Helper to split call_id in all relevant class methods.

    Use a decorator as all methods are not implemented directly
    in this class.
    """

    def split_method_decorator(method):
        def split_method(self, call_id, *args, **kwargs):
            call_id = self._split_id(call_id)
            return method(self, call_id, *args, **kwargs)

        return split_method

    for method in [
        "load_item",
        "dump_item",
        "clear_item",
        "contains_item",
        "get_item_info",
        "get_metadata",
        "store_metadata",
    ]:
        setattr(cls, method, split_method_decorator(getattr(StoreBackendMixin, method)))
    return cls


@_split_decorator
class FileSystemStoreBackend(StoreBackendBase, StoreBackendMixin):
    """A StoreBackend used with local or network file systems."""

    _open_item = staticmethod(open)
    _item_exists = staticmethod(os.path.exists)
    _unlink_item = staticmethod(os.unlink)
    _move_item = staticmethod(concurrency_safe_rename)

    def clear_location(self, location):
        """Delete location on store."""
        if location == self.location:
            rm_subdirs(location)
        else:
            shutil.rmtree(location, ignore_errors=True)

    def create_location(self, location):
        """Create object location on store"""
        mkdirp(location)

    def get_items(self):
        """Returns the whole list of items available in the store."""
        items = []
        prefix = self._workspace_prefix()
        root = os.path.join(self.location, *prefix) if prefix else self.location

        for dirpath, _, filenames in os.walk(root):
            parent, basename = os.path.split(dirpath)
            if not _check_hex(basename, 32):
                if not _check_hex(basename, 29):
                    continue
                if not _check_hex(os.path.basename(parent), 3):
                    continue

            output_filename = os.path.join(dirpath, "output.pkl")
            try:
                last_access = os.path.getatime(output_filename)
            except OSError:
                try:
                    last_access = os.path.getatime(dirpath)
                except OSError:
                    # The directory has already been deleted
                    continue

            last_access = datetime.datetime.fromtimestamp(last_access)
            try:
                full_filenames = [os.path.join(dirpath, fn) for fn in filenames]
                dirsize = sum(os.path.getsize(fn) for fn in full_filenames)
            except OSError:
                # Either output_filename or one of the files in
                # dirpath does not exist any more. We assume this
                # directory is being cleaned by another process already
                continue

            items.append(CacheItemInfo(dirpath, dirsize, last_access))

        return items

    def configure(self, location, verbose=1, backend_options=None):
        """Configure the store backend.

        For this backend, valid store options are 'compress' and 'mmap_mode'
        """
        if backend_options is None:
            backend_options = {}

        # setup location directory
        self.location = location
        follow_location = None
        if not os.path.exists(self.location):
            # The directory may be gone because the cache that used to live
            # here was relocated online.  Follow the workspace registry before
            # creating anything, so a new client configured with the old path
            # resolves the workspace instead of starting an empty cache.
            registered = _relocation.registry_lookup_by_location(location)
            if registered is not None:
                follow_location = registered[1]
                self.location = follow_location
            mkdirp(self.location)
        if follow_location is not None:
            os.makedirs(self.location, exist_ok=True)

        # Get info
        info_path = os.path.join(self.location, "store_backend_info.json")
        info = _read_store_info_safe(self.location)
        if info is None:
            # Cache directory without info.
            # As long as it has subdirectories,
            # we consider it uses an old cache tree
            with os.scandir(self.location) as entries:
                for entry in entries:
                    if entry.is_dir():
                        info = {"cache_version": 1, "require_update": True}
                        break
            if info is None:
                info = {"cache_version": 2, "require_update": False}
        info, info_changed = _ensure_store_workspace_info(self.location, info)
        if not os.path.exists(info_path) or info_changed:
            with open(info_path, "wb") as file:
                file.write(json.dumps(info).encode("utf-8"))

        # Follow an online relocation: the store this backend was configured
        # for may have been moved to another disk.  Once a redirection has
        # been published, the old location is never consulted again.  The
        # workspace identity is the one recorded in the redirected metadata:
        # the destination may be owned by a different workspace.
        target = info.get("relocated_to")
        relocated_workspace = info.get("workspace_id")
        relocated_generation = info.get("generation", 0)
        if target and os.path.isdir(target):
            self.location = target
            info = _read_store_info_safe(target) or info
            info, info_changed = _ensure_store_workspace_info(target, info)

        # ``self.location`` is what every operation uses; it changes when the
        # store is relocated (or when another process relocated it).
        # ``self.configured_location`` is the path this backend was created
        # with, kept for callers that need the original location.
        self.configured_location = location
        state = self._runtime()
        if target and os.path.isdir(target):
            state["workspace_id"] = relocated_workspace
            state["generation"] = relocated_generation
            state["relocated"] = True
            _relocation.registry_remember(
                relocated_workspace, self.location, relocated_generation
            )
        else:
            state["workspace_id"] = info.get("workspace_id")
            state["generation"] = info.get("generation", 0)
        state["relocation_id"] = info.get("relocation_id")
        self._refresh_scope()

        # Warn if an update is required
        if info["require_update"]:
            true_location = (
                f"'{os.path.dirname(location)}'"
                if os.path.basename(location) == "joblib"
                else f"pathlib.Path('{location}')"
            )
            warnings.warn(
                f"The FileSystemStoreBackend at '{self.location}' may contains "
                "items using old cache storage tree.\n"
                "The joblib cache tree has recently been updated "
                "for efficiency reasons.\n"
                "Starting with joblib 1.9, the old cache tree "
                "will no longer be supported.\n"
                f"Please run `joblib.Memory({true_location}).update_cache_tree()` "
                "to update your cache tree."
            )

        # Using old split method for older cache version
        if info["cache_version"] == 1:
            self._split_id = types.MethodType(_old_split_id, self)

        # Automatically add `.gitignore` file to the cache folder.
        # XXX: the condition is necessary because in `Memory.__init__`, the user
        # passed `location` param is modified to be either `{location}` or
        # `{location}/joblib` depending on input type (`pathlib.Path` vs `str`).
        # The proper resolution of this inconsistency is tracked in:
        # https://github.com/joblib/joblib/issues/1684
        cache_directory = (
            os.path.dirname(self.location)
            if os.path.dirname(self.location)
            and os.path.basename(self.location) == "joblib"
            else self.location
        )
        gitignore = os.path.join(cache_directory, ".gitignore")
        if not os.path.exists(gitignore):
            try:
                os.makedirs(self.location, exist_ok=True)
                with open(gitignore, "w") as file:
                    file.write("# Created by joblib automatically.\n")
                    file.write("*\n")
            except OSError as e:
                warnings.warn(f"Unable to write {gitignore}. Exception: {e}.")

        # item can be stored compressed for faster I/O
        self.compress = backend_options.get("compress", False)

        # FileSystemStoreBackend can be used with mmap_mode options under
        # certain conditions.
        mmap_mode = backend_options.get("mmap_mode")
        if self.compress and mmap_mode is not None:
            warnings.warn(
                "Compressed items cannot be memmapped in a "
                "filesystem store. Option will be ignored.",
                stacklevel=2,
            )

        self.mmap_mode = mmap_mode
        self.verbose = verbose

    # ------------------------------------------------------------------
    # Online relocation implementation
    # ------------------------------------------------------------------

    def relocate(self, target):
        """Move this store to ``target`` while readers and writers keep using it.

        The store is copied to ``target`` (which may already host another
        workspace), then ``target`` is published as the new home of this
        workspace both on the old location and in the workspace registry.
        Existing backends follow the publication on their next operation; a
        running :class:`joblib.Memory` is updated in place.

        Returns the path of the new store.
        """
        target = os.path.abspath(os.fspath(target))
        source = self.location
        if not source:
            raise ValueError("Cannot relocate a store without a location")
        if os.path.abspath(source) == target:
            return target

        # The workspace identity is stable for the whole relocation: it is
        # resolved before taking the locks so that a workspace hosted in
        # ``target`` (another cache on the same new disk) keeps its own id.
        state = self._runtime()
        workspace_id = state.get("workspace_id")
        if workspace_id is None:
            workspace_id = (_read_store_info_safe(source) or {}).get("workspace_id")
        relocation_id = uuid.uuid4().hex

        with _relocation.multi_store_lock([source, target]):
            source_info = _read_store_info_safe(source)
            if source_info is not None:
                redirect = source_info.get("relocated_to")
                if redirect and os.path.isdir(redirect):
                    self._adopt_location(redirect)
                    return redirect

            info = _relocation.ensure_workspace_info(
                source_info, workspace_id=workspace_id
            )
            os.makedirs(target, exist_ok=True)
            foreign_info = _read_store_info_safe(target)
            target_info = _relocation.ensure_workspace_info(foreign_info)
            # Does ``target`` already belong to a *different* cache?  A
            # directory that was just created (or that only has no metadata
            # at all) is adopted by the workspace being moved.
            hosts_other_workspace = (
                foreign_info is not None
                and target_info.get("workspace_id") is not None
                and target_info["workspace_id"] != info["workspace_id"]
            )

            copied = _relocation.copy_tree(source, target)
            # Re-copy once more to catch results written by ongoing clients
            # during the first pass.  Files are never overwritten, so newer
            # values written directly to the target win.
            for relative in _relocation.copy_tree(source, target):
                if relative not in copied:
                    copied.append(relative)

            if hosts_other_workspace:
                _relocation.write_store_info(target, target_info)
                prefix = _relocation.workspace_scope(info["workspace_id"])
                copied = [
                    relative
                    for relative in copied
                    if not relative.startswith(_relocation.WORKSPACE_DIR + "/")
                ]
                _relocation.move_files_into_prefix(target, prefix, copied)
                scope_dir = os.path.join(target, *prefix)
                scope_info = _relocation.ensure_workspace_info(
                    _read_store_info_safe(scope_dir),
                    workspace_id=info["workspace_id"],
                )
                scope_info["workspace_id"] = info["workspace_id"]
                scope_info["generation"] = info.get("generation", 0)
                scope_info["relocated_from"] = source
                scope_info["relocation_id"] = relocation_id
                _relocation.write_store_info(scope_dir, scope_info)
            else:
                target_info["workspace_id"] = info["workspace_id"]
                target_info["generation"] = info.get("generation", 0)
                target_info["relocated_from"] = source
                target_info["relocation_id"] = relocation_id
                _relocation.write_store_info(target, target_info)

            info.update(
                {
                    "relocated_to": target,
                    "relocation_id": relocation_id,
                }
            )
            _relocation.write_store_info(source, info)
            _relocation.registry_remember(
                info["workspace_id"],
                target,
                info.get("generation", 0),
                previous=[source],
            )

        self._record_relocation(info, target, source)
        state["workspace_id"] = info["workspace_id"]
        state["relocation_id"] = relocation_id
        self._refresh_scope()
        self._sync_memory_locations(target)
        return target

    def _sync_memory_locations(self, target):
        """Update the ``Memory`` objects sharing this backend, if any."""
        for memory in list(_MEMORIES.get(self, ())):
            try:
                memory._on_store_relocated(target)
            except Exception:  # pragma: no cover - defensive
                pass

    def generation_snapshot(self):
        """Current generation of the workspace represented by this backend."""
        state = _BACKEND_RUNTIME.get(self) or {}
        if state.get("scope_prefix"):
            # A workspace hosted side by side with the directory owner
            # records its own generation in its scope directory.  The store
            # metadata belongs to the owner and must not be consulted.
            scope_dir = os.path.join(self.location, *state["scope_prefix"])
            scope_info = _read_store_info_safe(scope_dir)
            if scope_info is None:
                return 0
            return scope_info.get("generation", 0)
        info = _read_store_info_safe(self.location)
        if not info:
            return state.get("generation")
        return info.get("generation", 0)

    def bump_generation(self):
        """Increment the generation of the workspace represented by this store.

        The generation is persisted atomically in the store metadata, so that
        references issued earlier (possibly by another process) can detect the
        invalidation.  Returns the new generation, or ``None`` when the store
        metadata cannot be written.
        """
        self._prepare_read()
        location = self.location
        state = self._runtime()
        prefix = self._workspace_prefix()
        with _relocation.store_lock(location):
            info = _read_store_info_safe(location)
            if info is None:
                info = {}
            if prefix:
                # The store is owned by another workspace: this workspace's
                # generation and metadata are recorded in its own scope
                # directory, next to its results.
                scope_dir = os.path.join(location, *prefix)
                try:
                    os.makedirs(scope_dir, exist_ok=True)
                except OSError:
                    return None
                scope_info = _read_store_info_safe(scope_dir) or {
                    "workspace_id": state.get("workspace_id"),
                    "generation": 0,
                }
                scope_info["workspace_id"] = state.get(
                    "workspace_id"
                ) or scope_info.get("workspace_id")
                scope_info["generation"] = scope_info.get("generation", 0) + 1
                try:
                    _relocation.write_store_info(scope_dir, scope_info)
                except OSError:
                    return None
                state["generation"] = scope_info["generation"]
                _relocation.registry_remember(
                    state["workspace_id"], location, scope_info["generation"]
                )
                return scope_info["generation"]
            # The owner of the directory bumps its own generation.  A clear
            # that runs after this workspace was relocated into the
            # directory is rejected rather than overwriting the owner's
            # identity: if the metadata no longer names this workspace, the
            # clear has nothing to invalidate here.
            if info.get("workspace_id") not in (None, state.get("workspace_id")):
                return None
            info = _relocation.ensure_workspace_info(
                info, workspace_id=state.get("workspace_id")
            )
            info["generation"] = info.get("generation", 0) + 1
            try:
                _relocation.write_store_info(location, info)
            except OSError:
                return None
            state["generation"] = info["generation"]
            state["workspace_id"] = info.get("workspace_id", state.get("workspace_id"))
            _relocation.registry_remember(
                state["workspace_id"], location, info["generation"]
            )
        return info["generation"]

    def _split_id(self, call_id):
        if len(call_id) == 0 or not _check_hex(call_id[-1], 32):
            return call_id
        return (*call_id[:-1], call_id[-1][:3], call_id[-1][3:])

    # XXX: To remove in joblib 1.9
    def update_cache_tree(self):
        self._prepare_read()
        # First info update
        info_path = os.path.join(self.location, "store_backend_info.json")
        previous = _read_store_info_safe(self.location) or {}
        info = _relocation.ensure_workspace_info(previous)
        info.update({"cache_version": 2, "require_update": True})
        with open(info_path, "wb") as file:
            file.write(json.dumps(info).encode("utf-8"))

        # Find old cache directories
        old_cache = []
        for dirpath, _, files in os.walk(self.location):
            if not _check_hex(os.path.basename(dirpath), 32):
                continue
            if not (("output.pkl" in files) or ("metadata.json" in files)):
                continue
            old_cache.append(dirpath)

        # Replace old cache directories
        for dirpath in old_cache:
            parent, basename = os.path.split(dirpath)
            newdir_parent = os.path.join(parent, basename[:3])
            newdir = os.path.join(newdir_parent, basename[3:])
            if os.path.exists(newdir):
                # If the new cache directory already exists,
                # it is replaced depending on the last modification time
                # of 'output.pkl'
                _replace_cache_dir(dirpath, newdir)
            else:
                os.makedirs(newdir_parent, exist_ok=True)
                os.replace(dirpath, newdir)

        # Second info update
        info["require_update"] = False
        with open(info_path, "wb") as file:
            file.write(json.dumps(info).encode("utf-8"))

    def __reduce__(self):
        return (
            _reconstructStoreBackend,
            (
                self.__class__,
                self.location,
                self.verbose,
                self.compress,
                self.mmap_mode,
            ),
        )
