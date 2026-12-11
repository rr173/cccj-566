"""Bounded-memory reconstruction helpers for the audit worker.

The stock joblib unpickler materializes every numpy array it reads.  For a
1 GiB cache that means a worker momentarily holds a full result in memory,
which defeats the purpose of auditing with a fixed RSS budget.  The helpers
here replace ``NumpyArrayWrapper.read`` inside the short-lived worker process
with a streaming implementation:

* the array bytes are read in chunks and fed to a SHA-256 digest;
* the reconstructed array is replaced by :class:`StreamedArray` -- a small,
  picklable placeholder carrying the digest and enough layout information to
  make :func:`joblib.hash` deterministic;
* object-dtype arrays (which contain a nested pickle stream) are delegated to
  the original implementation, because their values cannot be summarized by
  a byte digest alone.

Because both the structural verification and the reload-by-result-id use the
same replacement, comparing fingerprints still proves that the two independent
reconstructions are identical.  The fingerprint is deliberately not expected
to equal ``joblib.hash`` of a fully materialized value; it hashes the stored
array bytes plus the array layout, which is what identifies the value.

This module is imported only inside the worker process.  The patch is applied
explicitly by :func:`install_streaming_arrays`.
"""

from __future__ import annotations

import hashlib

_CHUNK = 1024 * 1024


class StreamedArray:
    """Placeholder for a numpy array whose bytes were streamed, not kept."""

    __slots__ = ("digest", "dtype_str", "shape", "strides", "order", "klass_name")

    def __init__(self, digest, dtype_str, shape, strides, order, klass_name):
        self.digest = digest
        self.dtype_str = dtype_str
        self.shape = tuple(int(dim) for dim in shape)
        self.strides = tuple(int(step) for step in strides)
        self.order = order
        self.klass_name = klass_name

    def __reduce__(self):
        return (
            _rebuild_streamed_array,
            (
                self.digest,
                self.dtype_str,
                self.shape,
                self.strides,
                self.order,
                self.klass_name,
            ),
        )

    def __eq__(self, other):
        if not isinstance(other, StreamedArray):
            return NotImplemented
        return (
            self.digest == other.digest
            and self.dtype_str == other.dtype_str
            and self.shape == other.shape
            and self.strides == other.strides
            and self.order == other.order
            and self.klass_name == other.klass_name
        )

    def __hash__(self):
        return hash((self.digest, self.dtype_str, self.shape, self.order))

    def __repr__(self):  # pragma: no cover - debugging aid
        return (
            f"StreamedArray(shape={self.shape!r}, dtype={self.dtype_str!r}, "
            f"order={self.order!r}, digest={self.digest[:12]}...)"
        )


def _rebuild_streamed_array(digest, dtype_str, shape, strides, order, klass_name):
    return StreamedArray(digest, dtype_str, shape, strides, order, klass_name)


def _contiguous_strides(shape, itemsize, order):
    """Strides of a freshly allocated contiguous array, without allocating."""
    if not shape:
        return ()
    strides = [0] * len(shape)
    if order == "F":
        running = itemsize
        for index, dim in enumerate(shape):
            strides[index] = running
            running *= dim
    else:
        running = itemsize
        for index in range(len(shape) - 1, -1, -1):
            strides[index] = running
            running *= shape[index]
    return tuple(strides)


def _read_exact(handle, size, template):
    """Read exactly ``size`` bytes, mirroring joblib's error message."""
    data = bytearray()
    while len(data) < size:
        block = handle.read(size - len(data))
        if not block:
            break
        data += block
    if len(data) != size:
        raise ValueError(
            "EOF: reading %s, expected %d bytes got %d"
            % (template, size, len(data))
        )
    return bytes(data)


def _stream_read(self, unpickler, ensure_native_byte_order):
    """Replacement for :meth:`NumpyArrayWrapper.read` with bounded memory."""
    np = unpickler.np
    if self.dtype.hasobject:
        # Nested pickle stream: delegate to the reference implementation.
        return _ORIGINAL_READ(self, unpickler, ensure_native_byte_order)

    shape = tuple(int(dim) for dim in self.shape)
    order = self.order
    dtype = self.dtype
    if ensure_native_byte_order:
        native = dtype.newbyteorder("=")
        if native != dtype:
            # ``_ensure_native_byte_order`` converts values; the *stored*
            # layout stays the same, so only the reported dtype changes.
            dtype = native

    count = 1
    for dim in shape:
        count *= dim

    # Alignment padding written by joblib >= 1.2.
    alignment = getattr(self, "numpy_array_alignment_bytes", None)
    if alignment is not None:
        padding_byte = unpickler.file_handle.read(1)
        if len(padding_byte) != 1:
            raise ValueError("EOF: reading array padding, expected 1 byte got 0")
        padding_length = padding_byte[0]
        if padding_length:
            _read_exact(unpickler.file_handle, padding_length, "array padding")

    total = count * dtype.itemsize
    digest = hashlib.sha256()
    remaining = total
    while remaining:
        block = unpickler.file_handle.read(min(_CHUNK, remaining))
        if not block:
            raise ValueError(
                "EOF: reading array data, expected %d bytes got %d"
                % (total, total - remaining)
            )
        digest.update(block)
        remaining -= len(block)

    klass = self.subclass
    klass_name = "%s.%s" % (getattr(klass, "__module__", "?"), getattr(klass, "__qualname__", getattr(klass, "__name__", "?")))
    if isinstance(klass, type) and np is not None:
        if issubclass(klass, np.ndarray) and klass is np.ndarray:
            klass_name = "numpy.ndarray"
    return StreamedArray(
        digest.hexdigest(),
        dtype.str,
        shape,
        _contiguous_strides(shape, dtype.itemsize, order),
        order,
        klass_name,
    )


_ORIGINAL_READ = None


def install_streaming_arrays():
    """Patch the joblib unpickler to stream numpy arrays.

    Returns the previous ``read`` implementation so the caller can restore it
    (the worker process does not need to, but tests do).
    """
    global _ORIGINAL_READ
    from joblib.numpy_pickle import NumpyArrayWrapper

    if _ORIGINAL_READ is None:
        _ORIGINAL_READ = NumpyArrayWrapper.read
    NumpyArrayWrapper.read = _stream_read
    return _ORIGINAL_READ


def restore_arrays(previous=None):
    from joblib.numpy_pickle import NumpyArrayWrapper

    if previous is not None:
        NumpyArrayWrapper.read = previous
    elif _ORIGINAL_READ is not None:
        NumpyArrayWrapper.read = _ORIGINAL_READ
