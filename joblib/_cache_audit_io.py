"""Bounded-memory streaming readers used by :mod:`joblib.cache_audit`.

This module is an implementation detail of the cache audit entry point.  It
only depends on the standard library so that importing it stays cheap; the
actual unpickling happens in an isolated worker process.

The central object is :class:`StreamReader`, a forward-only file-like object
that decompresses a joblib ``output.pkl`` in small chunks and records, for
every decoded chunk, the range of *compressed* bytes that produced it.  This
mapping is what allows the audit to report a locatable input offset when a
pickle ends before its object boundary or when a decompressor detects a
checksum error.
"""

from __future__ import annotations

import bz2
import hashlib
import io
import lzma
import os
import zlib

# Raw bytes read from disk per iteration, and the maximum amount of decoded
# data a single decompressor call may return.  Both are deliberately small so
# that auditing a multi-GiB cache does not need more than a few MiB of live
# buffers regardless of how compressible the data is.
RAW_CHUNK = 256 * 1024
MAX_DECODED_CHUNK = 1024 * 1024

_GZIP_PREFIX = b"\x1f\x8b"
_BZ2_PREFIX = b"BZh"
_XZ_PREFIX = b"\xfd\x37\x7a\x58\x5a\x00"
_LZMA_PREFIX = b"\x5d\x00"
_LZ4_PREFIX = b"\x04\x22\x4d\x18"
_ZFILE_PREFIX = b"ZF"
_ZLIB_PREFIX = b"\x78"

SUPPORTED_COMPRESSIONS = ("none", "zlib", "gzip", "bz2", "xz", "lzma")
UNSUPPORTED_COMPRESSIONS = ("lz4", "compat")

# First bytes of a protocol 0/1/2 pickle stream.  Used to recognise an
# uncompressed joblib file whose first byte is not one of the compression
# magics, so that genuine unknown magics can be reported as such.
_PICKLE_START = frozenset(
    b"\x80(]}lcdubpNSTVvIGMJFKnrstqghj0-9."
)


class AuditIOError(Exception):
    """Base class for decoding failures detected while reading a file."""


class DecompressionFailure(AuditIOError):
    """A decompressor rejected a range of compressed bytes."""

    def __init__(self, message, compressed_offset, compressed_end):
        super().__init__(message)
        self.compressed_offset = compressed_offset
        self.compressed_end = compressed_end


def canonical_compression_name(name):
    """Return the user-facing name for a detected compressor."""
    return "none" if name in (None, "not-compressed") else name


def compression_from_magic(first_bytes):
    """Detect a joblib compression format from the actual file bytes.

    Returns ``(name, magic_hex)`` where ``name`` is ``"none"`` for a pickle
    stream, one of the supported compressor names, ``"lz4"``/``"compat"``
    for known but unsupported joblib formats, ``"unknown"`` when no known
    magic matches, or ``"empty"`` for an empty file.
    """
    if not first_bytes:
        return "empty", ""
    magic = first_bytes.hex()
    if first_bytes.startswith(_GZIP_PREFIX):
        return "gzip", magic[:4]
    if first_bytes.startswith(_BZ2_PREFIX) and len(first_bytes) >= 4:
        if first_bytes[3:4] in b"123456789":
            return "bz2", magic[:8]
    if first_bytes.startswith(_XZ_PREFIX):
        return "xz", magic[:12]
    if first_bytes.startswith(_LZ4_PREFIX):
        return "lz4", magic[:8]
    if first_bytes.startswith(_ZFILE_PREFIX):
        return "compat", magic[:4]
    if first_bytes.startswith(_LZMA_PREFIX):
        return "lzma", magic[:4]
    if first_bytes.startswith(_ZLIB_PREFIX) and len(first_bytes) >= 2:
        cmf, flg = first_bytes[0], first_bytes[1]
        if (cmf * 256 + flg) % 31 == 0 and (flg & 0x20) == 0:
            return "zlib", magic[:4]
    if first_bytes[0] == 0x80:
        return "none", magic[:2]
    if first_bytes[0] in _PICKLE_START:
        return "none", magic[:2]
    return "unknown", magic[:8]


class StreamReader:
    """Forward-only, bounded-memory view of a decompressed pickle stream."""

    def __init__(self, fileobj, compression, filename=""):
        self.fileobj = fileobj
        self.filename = filename
        self.compression = canonical_compression_name(compression)
        self._raw_pos = fileobj.tell()
        try:
            self.file_size = os.fstat(fileobj.fileno()).st_size
        except (AttributeError, OSError):
            self.file_size = None

        self._buf = b""
        self._buf_pos = 0
        self._produced_end = 0
        self._decoded_pos = 0

        # (decoded_start, decoded_end, compressed_start, compressed_end)
        self._segments = []
        self.members = []

        self._dec = None
        self._member_open = False
        self._started = False
        self._pending_eof = None
        self._z_tail = None
        self._z_tail_offset = 0
        self._buffered_decoder = False

        self.truncated = False
        self.trailing_range = None
        self.decode_failure = None

        self.sha_raw = hashlib.sha256()
        self.sha_decoded = hashlib.sha256()
        self._sha_pickle = hashlib.sha256()

    # -- state -------------------------------------------------------------
    @property
    def decoded_pos(self):
        return self._decoded_pos

    @property
    def raw_bytes_read(self):
        return self._raw_pos

    @property
    def decoded_bytes(self):
        return self._produced_end

    def pickle_digest(self):
        return self._sha_pickle.copy()

    def locate(self, decoded_offset):
        """Map a decoded offset to the raw range that produced it."""
        if decoded_offset < 0:
            decoded_offset = 0
        for d_start, d_end, c_start, c_end in self._segments:
            if d_start <= decoded_offset < d_end:
                return c_start, c_end
        if self._segments:
            if decoded_offset <= self._segments[0][0]:
                return self._segments[0][2], self._segments[0][3]
            return self._segments[-1][2], self._segments[-1][3]
        return 0, 0

    # -- low level ---------------------------------------------------------
    def _read_raw(self, size):
        data = self.fileobj.read(size)
        if data:
            self.sha_raw.update(data)
            self._raw_pos += len(data)
        return data

    def _emit(self, data, c_start, c_end):
        if not data:
            return
        d_start = self._produced_end
        d_end = d_start + len(data)
        self._segments.append((d_start, d_end, c_start, c_end))
        self.sha_decoded.update(data)
        self._produced_end = d_end
        self._buf = data
        self._buf_pos = 0

    def _consume(self, data):
        self._decoded_pos += len(data)
        self._sha_pickle.update(data)
        return data

    # -- decompressor setup ------------------------------------------------
    def _start_member(self, compressed_start):
        self._member_open = True
        self.members.append(
            {
                "compressed_start": compressed_start,
                "decoded_start": self._produced_end,
                "compressed_end": None,
                "decoded_end": None,
            }
        )
        self._z_tail = None
        self._buffered_decoder = False
        name = self.compression
        if name == "zlib":
            self._dec = zlib.decompressobj(15)
        elif name == "gzip":
            self._dec = zlib.decompressobj(31)
        elif name == "bz2":
            self._dec = bz2.BZ2Decompressor()
        elif name in ("xz", "lzma"):
            fmt = lzma.FORMAT_XZ if name == "xz" else lzma.FORMAT_ALONE
            self._dec = lzma.LZMADecompressor(format=fmt)
        else:  # pragma: no cover - guarded by the caller
            raise AuditIOError(f"unsupported compressor {name!r}")

    def _finish_member(self, compressed_end):
        if not self.members or not self._member_open:
            return
        member = self.members[-1]
        member["compressed_end"] = compressed_end
        member["decoded_end"] = self._produced_end
        self._member_open = False
        self._dec = None

    def _is_next_member(self, data):
        if not data:
            return False
        if self.compression == "zlib":
            return compression_from_magic(data[:8])[0] == "zlib"
        if self.compression == "gzip":
            return data.startswith(_GZIP_PREFIX)
        if self.compression == "bz2":
            return compression_from_magic(data[:8])[0] == "bz2"
        if self.compression == "xz":
            return data.startswith(_XZ_PREFIX)
        if self.compression == "lzma":
            return data.startswith(_LZMA_PREFIX)
        return False

    # -- decompression pumps ----------------------------------------------
    def _pump_zlib(self, raw, raw_offset):
        """Feed a zlib/gzip decompressor, returning a small status tuple.

        One of ``("data",)``, ``("eof", (consumed_end, unused))`` or
        ``("need_input",)``.
        """
        dec = self._dec
        if self._z_tail is not None:
            pending = self._z_tail
            pos = self._z_tail_offset
            self._z_tail = None
        else:
            pending = raw
            pos = raw_offset
        while True:
            try:
                out = dec.decompress(pending, MAX_DECODED_CHUNK)
            except zlib.error as exc:
                raise DecompressionFailure(str(exc), pos, pos + len(pending))
            if dec.eof:
                unused = dec.unused_data
                consumed_end = pos + len(pending) - len(unused)
                if out:
                    self._emit(out, pos, consumed_end)
                    self._pending_eof = (consumed_end, unused)
                    return ("data",)
                self._finish_member(consumed_end)
                return ("eof", (consumed_end, unused))
            tail = dec.unconsumed_tail
            if out:
                consumed = len(pending) - len(tail)
                self._emit(out, pos, pos + consumed)
                if tail:
                    self._z_tail = tail
                    self._z_tail_offset = pos + consumed
                return ("data",)
            if tail:
                # No output but input remains: loop on the tail.  The tail
                # strictly shrinks whenever the decompressor makes progress.
                consumed = len(pending) - len(tail)
                if consumed == 0 and len(tail) == len(pending):
                    raise DecompressionFailure(
                        "decompressor made no progress", pos, pos + len(pending)
                    )
                pos += consumed
                pending = tail
                continue
            return ("need_input",)

    def _pump_other(self, raw, raw_offset):
        """Feed a bz2/lzma decompressor.  Same status tuples as zlib."""
        dec = self._dec
        try:
            if self._buffered_decoder:
                out = dec.decompress(b"", MAX_DECODED_CHUNK)
            else:
                out = dec.decompress(raw, MAX_DECODED_CHUNK)
        except (OSError, EOFError, ValueError, lzma.LZMAError) as exc:
            raise DecompressionFailure(str(exc), raw_offset, raw_offset + len(raw))
        if dec.eof:
            unused = dec.unused_data
            consumed_end = raw_offset + len(raw) - len(unused)
            self._buffered_decoder = False
            if out:
                self._emit(out, raw_offset, consumed_end)
                self._pending_eof = (consumed_end, unused)
                return ("data",)
            self._finish_member(consumed_end)
            return ("eof", (consumed_end, unused))
        self._buffered_decoder = not dec.needs_input
        if out:
            # bz2/lzma do not expose how much of ``raw`` was consumed, so the
            # whole chunk is attributed.  Ranges stay locatable, just coarser.
            self._emit(out, raw_offset, raw_offset + len(raw))
            return ("data",)
        return ("need_input",)

    def _pump(self, raw, raw_offset):
        if self.compression in ("zlib", "gzip"):
            return self._pump_zlib(raw, raw_offset)
        return self._pump_other(raw, raw_offset)

    # -- filling -----------------------------------------------------------
    def _fill(self):
        if self._buf_pos < len(self._buf):
            return True
        self._buf = b""
        self._buf_pos = 0

        if self.compression == "none":
            start = self._raw_pos
            data = self._read_raw(RAW_CHUNK)
            if not data:
                return False
            self._emit(data, start, self._raw_pos)
            return True

        while True:
            # Finish bookkeeping for a member whose last chunk was emitted.
            if self._pending_eof is not None:
                consumed_end, unused = self._pending_eof
                self._pending_eof = None
                self._finish_member(consumed_end)
                if unused:
                    if not self._is_next_member(unused):
                        self.trailing_range = (
                            consumed_end,
                            consumed_end + len(unused),
                        )
                        return False
                    self._start_member(consumed_end)
                    status = self._pump(unused, consumed_end)
                    if status[0] == "data":
                        return True
                    if status[0] == "eof":
                        self._pending_eof = status[1]
                    continue
                # No leftover bytes: fall through and read more raw data.

            if not self._started:
                raw = self._read_raw(RAW_CHUNK)
                if not raw:
                    return False
                raw_offset = self._raw_pos - len(raw)
                if not self._is_next_member(raw):
                    self.trailing_range = (raw_offset, raw_offset + len(raw))
                    return False
                self._started = True
                self._start_member(raw_offset)
                status = self._pump(raw, raw_offset)
            elif self._z_tail is not None:
                status = self._pump(b"", self._z_tail_offset)
            elif self._buffered_decoder:
                status = self._pump(b"", self._raw_pos)
            else:
                raw = self._read_raw(RAW_CHUNK)
                if not raw:
                    if self._member_open and self._dec is not None:
                        self.truncated = True
                    return False
                raw_offset = self._raw_pos - len(raw)
                status = self._pump(raw, raw_offset)

            if status[0] == "data":
                return True
            if status[0] == "eof":
                self._pending_eof = status[1]
                continue
            # ("need_input",) -> loop and read more raw bytes.

    # -- file-like API -----------------------------------------------------
    def read(self, size=-1):
        if size == 0:
            return b""
        if size is None or size < 0:
            chunks = []
            while self._fill():
                chunks.append(self._buf[self._buf_pos :])
                self._buf_pos = len(self._buf)
            return self._consume(b"".join(chunks))
        out = []
        remaining = size
        while remaining > 0 and self._fill():
            take = min(remaining, len(self._buf) - self._buf_pos)
            out.append(self._buf[self._buf_pos : self._buf_pos + take])
            self._buf_pos += take
            remaining -= take
        return self._consume(b"".join(out))

    def readline(self):
        out = bytearray()
        while True:
            if self._buf_pos >= len(self._buf):
                if not self._fill():
                    break
            idx = self._buf.find(b"\n", self._buf_pos)
            if idx >= 0:
                out += self._buf[self._buf_pos : idx + 1]
                self._buf_pos = idx + 1
                break
            out += self._buf[self._buf_pos :]
            self._buf_pos = len(self._buf)
        return self._consume(bytes(out))

    def tell(self):
        return self._decoded_pos

    def seek(self, *args, **kwargs):  # pragma: no cover - defensive
        raise io.UnsupportedOperation("cache audit stream is forward-only")

    def drain(self):
        """Consume and discard the rest of the decoded stream."""
        while self._fill():
            self._buf_pos = len(self._buf)

    def finish_state(self):
        return {
            "truncated": self.truncated,
            "trailing_range": self.trailing_range,
            "decoded_bytes": self._produced_end,
            "consumed_decoded_bytes": self._decoded_pos,
            "raw_bytes_read": self._raw_pos,
        }
