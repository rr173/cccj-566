"""Tests for the optional online relocation ("disk swap") of a Memory cache.

The tests exercise the guarantees of :meth:`joblib.Memory.relocate`:

* results cached before, during and after a relocation keep hitting;
* two workspaces sharing a store never leak results into each other;
* references issued by ``call_and_shelve`` remain readable from a process
  that only sees the new disk;
* clearing a workspace invalidates the references issued for it, even if the
  same arguments are computed again, and leaves other workspaces untouched;
* a computation that started before a relocation still persists its result in
  the new store, even when the old disk is removed before it completes.
"""

import os
import pickle
import shutil
import threading

import pytest

from joblib import Memory
from joblib.memory import MemorizedResult, WorkspaceInvalidatedError


def _make_memory(location, name, result_tag):
    def func(x):
        return (result_tag, x)

    func.__name__ = name
    func.__qualname__ = name
    func.__module__ = "svc_" + result_tag
    memory = Memory(location=location, verbose=0)
    return memory, memory.cache(func)


def test_relocate_keeps_existing_results_and_references(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    memory, cached = _make_memory(str(old), "func", "A")
    for i in range(3):
        assert cached(i) == ("A", i)
    reference = cached.call_and_shelve(1)

    memory.relocate(str(new))

    # Same objects keep hitting, without recomputation.
    assert cached(0) == ("A", 0)
    assert cached(1) == ("A", 1)
    assert cached.check_call_in_cache(2)
    assert memory.store_backend.location == os.path.join(str(new), "joblib")

    # A new client configured with the new location sees the same values.
    _, cached_new = _make_memory(str(new), "func", "A")
    assert cached_new.check_call_in_cache(2)
    assert cached_new(2) == ("A", 2)

    # A new client still configured with the old location follows the
    # redirection.
    _, cached_old = _make_memory(str(old), "func", "A")
    assert cached_old(2) == ("A", 2)

    # The reference was issued before the relocation and still works.
    assert reference.get() == ("A", 1)


def test_old_disk_can_be_removed_after_relocation(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    memory, cached = _make_memory(str(old), "func", "A")
    cached(1)
    reference = cached.call_and_shelve(2)
    memory.relocate(str(new))
    shutil.rmtree(old)

    # Everything resolves from the new disk only, including a reference
    # unpickled in a process that can only reach the new disk.
    restored = pickle.loads(pickle.dumps(reference))
    assert restored.get() == ("A", 2)
    assert cached(1) == ("A", 1)
    assert cached(3) == ("A", 3)
    assert cached.check_call_in_cache(3)

    _, fresh = _make_memory(str(new), "func", "A")
    assert fresh(1) == ("A", 1)
    assert fresh.check_call_in_cache(1)


def test_relocate_into_disk_hosting_another_workspace(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    memory_a, cached_a = _make_memory(str(old), "func", "A")
    memory_b, cached_b = _make_memory(str(new), "func", "B")
    # Identical function name and arguments, different results.
    assert cached_a(1) == ("A", 1)
    assert cached_b(1) == ("B", 1)
    reference_a = cached_a.call_and_shelve(1)
    reference_b = cached_b.call_and_shelve(1)

    memory_a.relocate(str(new))

    assert cached_a(1) == ("A", 1)
    assert cached_b(1) == ("B", 1)
    assert reference_a.get() == ("A", 1)
    assert reference_b.get() == ("B", 1)
    # Already-written results are not recomputed.
    assert cached_a.check_call_in_cache(1)
    assert cached_b.check_call_in_cache(1)

    # Fresh clients on the new disk resolve the right workspace by function
    # name: the host keeps the flat layout, the relocated one a prefix.
    _, fresh_b = _make_memory(str(new), "func", "B")
    assert fresh_b(1) == ("B", 1)
    assert fresh_b.check_call_in_cache(1)


def test_clear_invalidates_references_of_its_workspace_only(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    memory_a, cached_a = _make_memory(str(old), "func", "A")
    memory_b, cached_b = _make_memory(str(new), "func", "B")
    cached_a(1)
    cached_b(1)
    reference_a = cached_a.call_and_shelve(1)
    reference_b = cached_b.call_and_shelve(1)
    memory_a.relocate(str(new))

    memory_a.clear(warn=False)

    # References of the cleared workspace fail explicitly, even after the
    # same arguments are computed again.
    with pytest.raises(KeyError):
        reference_a.get()
    assert cached_a(1) == ("A", 1)
    with pytest.raises(KeyError):
        reference_a.get()

    # The other workspace is untouched.
    assert cached_b.check_call_in_cache(1)
    assert reference_b.get() == ("B", 1)
    assert cached_b(1) == ("B", 1)

    # Clearing the other workspace leaves the first one intact.
    memory_b.clear(warn=False)
    assert cached_a(1) == ("A", 1)
    with pytest.raises(KeyError):
        reference_b.get()


def test_clear_before_relocation(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    memory, cached = _make_memory(str(old), "func", "A")
    cached(1)
    reference = cached.call_and_shelve(1)
    memory.clear(warn=False)
    memory.relocate(str(new))
    with pytest.raises(KeyError):
        reference.get()


def test_clearing_refuses_to_clear_the_host_workspace(tmp_path):
    """A workspace relocated into another one's directory only clears its own
    results, in both directions."""
    old = tmp_path / "old"
    new = tmp_path / "new"
    memory_a, cached_a = _make_memory(str(old), "func", "A")
    memory_b, cached_b = _make_memory(str(new), "func", "B")
    cached_a(1)
    cached_b(1)
    reference_b = cached_b.call_and_shelve(1)
    memory_a.relocate(str(new))
    shutil.rmtree(old)

    memory_a.clear(warn=False)
    assert cached_b.check_call_in_cache(1)
    assert reference_b.get() == ("B", 1)
    assert cached_a(1) == ("A", 1)

    reference_a = cached_a.call_and_shelve(1)
    memory_b.clear(warn=False)
    assert cached_a.check_call_in_cache(1)
    assert reference_a.get() == ("A", 1)
    with pytest.raises(KeyError):
        reference_b.get()


def test_late_value_after_clear_is_not_a_cache_hit(tmp_path):
    memory = Memory(location=str(tmp_path / "cache"), verbose=0)

    started = threading.Event()
    release = threading.Event()

    def slow(x):
        started.set()
        release.wait(10)
        return x * 2

    slow.__module__ = "svc_slow"
    cached = memory.cache(slow)
    result = {}

    def compute():
        result["value"] = cached(21)

    thread = threading.Thread(target=compute)
    thread.start()
    assert started.wait(10)
    memory.clear(warn=False)
    release.set()
    thread.join()

    # The call started before the clear returns its own value...
    assert result["value"] == 42
    # ...but the late value must not become a cache hit.
    assert not cached.check_call_in_cache(21)
    assert cached(21) == 42


def test_computation_started_before_relocation_persists_in_new_store(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    memory, cached = _make_memory(str(old), "func", "A")

    started = threading.Event()
    release = threading.Event()

    def long_func(x):
        started.set()
        release.wait(10)
        return ("A", x)

    long_func.__module__ = "svc_long"
    long_cached = memory.cache(long_func)
    result = {}

    def compute():
        result["value"] = long_cached(7)

    thread = threading.Thread(target=compute)
    thread.start()
    assert started.wait(10)
    memory.relocate(str(new))
    shutil.rmtree(old)
    release.set()
    thread.join()

    assert result["value"] == ("A", 7)
    assert long_cached.check_call_in_cache(7)
    _, fresh = _make_memory(str(new), "x", "A")
    assert fresh.store_backend.location == os.path.join(str(new), "joblib")


def test_concurrent_writes_during_relocation(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    _, cached_b = _make_memory(str(new), "func_b", "B")
    cached_b(0)

    errors = []
    references = []

    def writer(location, name, tag, start, count):
        try:
            _, cached = _make_memory(str(location), name, tag)
            for value in range(start, start + count):
                assert cached(value) == (tag, value)
                if tag == "A":
                    references.append(cached.call_and_shelve(value))
        except Exception as exc:  # pragma: no cover - diagnostic
            errors.append(exc)

    memory_a, _ = _make_memory(str(old), "func", "A")
    threads = [
        threading.Thread(target=writer, args=(old, "func", "A", 100, 15)),
        threading.Thread(target=writer, args=(new, "func_b", "B", 100, 15)),
    ]
    for thread in threads:
        thread.start()
    memory_a.relocate(str(new))
    for thread in threads:
        thread.join()

    assert errors == []
    _, cached_a = _make_memory(str(old), "func", "A")
    _, cached_b_fresh = _make_memory(str(new), "func_b", "B")
    for value in range(100, 115):
        assert cached_a(value) == ("A", value)
        assert cached_b_fresh(value) == ("B", value)
    shutil.rmtree(old)
    for reference in references:
        assert reference.get()[0] == "A"
    assert cached_b(0) == ("B", 0)


def test_relocate_requires_a_cache():
    memory = Memory(location=None, verbose=0)
    with pytest.raises(ValueError):
        memory.relocate("somewhere")


def test_memorized_result_is_still_reconstructible(tmp_path):
    memory, cached = _make_memory(str(tmp_path / "cache"), "func", "A")
    result = cached.call_and_shelve(3)
    restored = eval(repr(result), {"MemorizedResult": MemorizedResult})
    assert restored.get() == result.get() == ("A", 3)
    assert isinstance(restored.workspace_id, str)
    assert restored.generation >= 0


def test_workspace_invalidated_error_is_a_keyerror(tmp_path):
    memory, cached = _make_memory(str(tmp_path / "cache"), "func", "A")
    reference = cached.call_and_shelve(1)
    memory.clear(warn=False)
    with pytest.raises(WorkspaceInvalidatedError):
        reference.get()
    assert issubclass(WorkspaceInvalidatedError, KeyError)


def test_relocation_does_not_change_pickled_backend_shape(tmp_path):
    memory, cached = _make_memory(str(tmp_path / "cache"), "func", "A")
    cached(1)
    reloaded = pickle.loads(pickle.dumps(memory))
    assert reloaded.store_backend.location == memory.store_backend.location
    assert reloaded.cache(cached.func)(1) == ("A", 1)


def test_old_path_client_without_registry_falls_back(tmp_path, monkeypatch):
    """Without a registry record, an old path that still exists follows the
    on-disk redirection; this test keeps the registry out of the picture."""
    registry = tmp_path / "registry"
    monkeypatch.setenv("JOBLIB_WORKSPACE_REGISTRY", str(registry))
    old = tmp_path / "old"
    new = tmp_path / "new"
    memory, cached = _make_memory(str(old), "func", "A")
    cached(1)
    memory.relocate(str(new))
    _, cached_old = _make_memory(str(old), "func", "A")
    assert cached_old(1) == ("A", 1)
    # The old client resolves the redirected store instead of re-creating a
    # cache next to the stale metadata.
    assert cached_old.store_backend.location == os.path.join(str(new), "joblib")
