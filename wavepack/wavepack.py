"""
wavepack: 可压缩、可随机访问的二维波形单文件格式 (W2DP)。

布局（所有多字节整数均为小端）：

    +---------------------------------------------------------------+
    | 文件头: b"W2DP" | u32 json_len | header_json | sha256(json)    |
    +---------------------------------------------------------------+
    | 瓦片记录 0                                                     |
    | 瓦片记录 ...                                                   |
    | 瓦片记录 N-1                                                   |
    +---------------------------------------------------------------+
    | 索引区 (定长记录的 numpy 结构化字节)                           |
    +---------------------------------------------------------------+
    | 尾部: b"W2DP-IDX" | u64 index_len | sha256(index)             |
    |       u64 index_offset | b"W2DP-END"                          |
    +---------------------------------------------------------------+

每条瓦片记录：

    u32 payload_len | payload | u32 crc32(payload)

其中 payload = 16 字节迷你头 + 压缩后的瓦片原始字节：

    u32 r0 | u32 c0 | u16 nr | u16 nc | u32 raw_len | compressed_bytes

读取时，索引（受 sha256 保护）给出每个瓦片的预期位置与压缩长度；记录自身
的长度字段、CRC32、迷你头中的行列身份、解压长度与形状都会被逐项校验。任何
一项不符都会抛出明确异常，绝不返回未校验的样本。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import struct
import zlib
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

try:  # zstandard 为可选依赖，缺失时回退到标准库 zlib
    import zstandard as _zstd
except ImportError:  # pragma: no cover - 取决于运行环境
    _zstd = None

__all__ = [
    "WaveformError",
    "HeaderError",
    "LocalDataError",
    "TruncatedFileError",
    "InvalidCoordinatesError",
    "WaveformReader",
    "write_waveform",
    "read_waveform",
    "load_metadata",
    "joblib_dump",
    "joblib_load",
]

# ---------------------------------------------------------------------------
# 异常类型
# ---------------------------------------------------------------------------


class WaveformError(Exception):
    """wavepack 所有异常的基类。"""


class HeaderError(WaveformError):
    """公共文件头、索引或尾部损坏：整个文件不可信。"""


class LocalDataError(WaveformError):
    """单个瓦片记录损坏（CRC、截断、解码、身份校验失败等）。"""


class TruncatedFileError(LocalDataError):
    """文件在预期数据之前结束。"""


class InvalidCoordinatesError(WaveformError):
    """请求的行区间或列号非法。"""


# ---------------------------------------------------------------------------
# 常量与结构
# ---------------------------------------------------------------------------

_MAGIC = b"W2DP"
_INDEX_MAGIC = b"W2DP-IDX"
_END_MAGIC = b"W2DP-END"
_VERSION = 1
_MAX_HEADER_JSON = 16 * 1024 * 1024

# 头部: magic(4) + u32 json_len
_HEADER_PREFIX = struct.Struct("<4sI")
# 瓦片记录外层: u32 payload_len ... u32 crc32
_RECORD_PREFIX = struct.Struct("<I")
_CRC32 = struct.Struct("<I")
# 迷你头: u32 r0, u32 c0, u16 nr, u16 nc, u32 raw_len
_MINI_HEADER = struct.Struct("<IIHHI")
_MINI_HEADER_SIZE = _MINI_HEADER.size  # 16
# 尾部: magic(8) u64 index_len 32s sha u64 index_offset magic(8)
_TRAILER = struct.Struct("<8sQ32sQ8s")
_TRAILER_SIZE = _TRAILER.size  # 64

_INDEX_DTYPE = np.dtype(
    [
        ("r0", "<u4"),
        ("c0", "<u4"),
        ("nr", "<u2"),
        ("nc", "<u2"),
        ("compressed_length", "<u4"),
    ]
)
_ALLOWED_KINDS = set("biufc")  # 非对象型数值（含复数）


# ---------------------------------------------------------------------------
# 字节计数文件对象：精确统计“从成品取得的数据”
# ---------------------------------------------------------------------------


class _CountingFile:
    """对底层二进制文件做只读包装，按实际 read 到的字节数计数。

    seek 不产生 I/O 数据量；短读同样按实际字节数计入。
    """

    def __init__(self, f):
        self._f = f
        self.bytes_read = 0

    def read(self, n: int = -1) -> bytes:
        data = self._f.read(n)
        self.bytes_read += len(data)
        return data

    def seek(self, *args):
        return self._f.seek(*args)

    def tell(self):
        return self._f.tell()

    def close(self):
        return self._f.close()

    @property
    def raw(self):
        return self._f


# ---------------------------------------------------------------------------
# 写入
# ---------------------------------------------------------------------------


def _check_array(array: np.ndarray) -> np.dtype:
    if not isinstance(array, np.ndarray):
        raise TypeError(f"输入必须是 numpy.ndarray，收到 {type(array)!r}")
    if array.ndim != 2:
        raise ValueError(f"只支持二维数组，收到 ndim={array.ndim}")
    dtype = array.dtype
    if dtype.kind not in _ALLOWED_KINDS:
        raise ValueError(f"只支持非对象型数值数组，收到 dtype={dtype!r}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("数组必须至少有一行且至少有一列")
    if dtype.itemsize > 16:
        raise ValueError(f"dtype 元素过大: {dtype!r}")
    return dtype


def write_waveform(
    path: os.PathLike | str,
    array: np.ndarray,
    *,
    tile_rows: int = 32,
    tile_cols: int = 256,
    codec: str = "zstd",
    compression_level: int | None = None,
) -> None:
    """把二维数值数组写入单个 wavepack 文件。

    参数
    ----
    path:
        输出文件路径。
    array:
        二维、非对象型 numpy 数值数组；行为采样时刻，列为信号。
    tile_rows, tile_cols:
        分块形状，决定随机读取的最小 I/O 粒度。默认 (32, 256)。
    codec:
        ``"zstd"``（默认，需要 zstandard 包）或 ``"zlib"``（标准库）。
    compression_level:
        压缩级别；默认 zstd=3、zlib=6。
    """
    dtype = _check_array(array)
    nrows, ncols = array.shape
    if not isinstance(tile_rows, int) or tile_rows < 1:
        raise ValueError("tile_rows 必须是正整数")
    if not isinstance(tile_cols, int) or tile_cols < 1:
        raise ValueError("tile_cols 必须是正整数")
    codec = codec.lower()
    if codec == "zstd":
        if _zstd is None:
            raise RuntimeError("未安装 zstandard，可改用 codec='zlib'")
        if compression_level is None:
            compression_level = 3
        cctx = _zstd.ZstdCompressor(level=compression_level)

        def compress(data: bytes) -> bytes:
            return cctx.compress(data)
    elif codec == "zlib":
        if compression_level is None:
            compression_level = 6
        if not 0 <= compression_level <= 9:
            raise ValueError("zlib 压缩级别必须在 0..9 之间")

        def compress(data: bytes) -> bytes:
            return zlib.compress(data, compression_level)
    else:
        raise ValueError(f"未知 codec {codec!r}，可选 'zstd' 或 'zlib'")

    nrt = (nrows + tile_rows - 1) // tile_rows
    nct = (ncols + tile_cols - 1) // tile_cols

    header = {
        "format": "W2DP",
        "version": _VERSION,
        "nrows": int(nrows),
        "ncols": int(ncols),
        "tile_rows": int(tile_rows),
        "tile_cols": int(tile_cols),
        "dtype": dtype.str,
        "codec": codec,
        "compression_level": int(compression_level),
    }
    header_json = json.dumps(header, sort_keys=True).encode("utf-8")
    if len(header_json) > _MAX_HEADER_JSON:
        raise HeaderError("文件头 JSON 超出上限")
    header_digest = hashlib.sha256(header_json).digest()

    # 先确定 data_offset，以便索引记录的文件偏移可由索引推导。
    data_offset = _HEADER_PREFIX.size + len(header_json) + 32

    index = np.empty(nrt * nct, dtype=_INDEX_DTYPE)
    tmp_path = os.fspath(path) + ".tmp"
    try:
        with open(tmp_path, "wb") as f:
            f.write(_HEADER_PREFIX.pack(_MAGIC, len(header_json)))
            f.write(header_json)
            f.write(header_digest)
            assert f.tell() == data_offset

            k = 0
            for tr in range(nrt):
                r0 = tr * tile_rows
                r1 = min(r0 + tile_rows, nrows)
                for tc in range(nct):
                    c0 = tc * tile_cols
                    c1 = min(c0 + tile_cols, ncols)
                    tile = np.ascontiguousarray(array[r0:r1, c0:c1])
                    nr, nc = tile.shape
                    raw = tile.view(np.uint8).tobytes()
                    raw_len = len(raw)
                    if raw_len > 0xFFFFFFFF:
                        raise ValueError("瓦片过大，超过 u32 容量")
                    compressed = compress(raw)
                    mini = _MINI_HEADER.pack(r0, c0, nr, nc, raw_len)
                    payload = mini + compressed
                    crc = zlib.crc32(payload) & 0xFFFFFFFF
                    f.write(_RECORD_PREFIX.pack(len(payload)))
                    f.write(payload)
                    f.write(_CRC32.pack(crc))
                    index[k] = (r0, c0, nr, nc, len(payload))
                    k += 1

            index_offset = f.tell()
            index_bytes = index.tobytes(order="C")
            f.write(index_bytes)
            index_digest = hashlib.sha256(index_bytes).digest()
            f.write(
                _TRAILER.pack(
                    _INDEX_MAGIC,
                    len(index_bytes),
                    index_digest,
                    index_offset,
                    _END_MAGIC,
                )
            )
        os.replace(tmp_path, os.fspath(path))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------


@dataclass
class _TileLocation:
    index: int
    r0: int
    c0: int
    nr: int
    nc: int
    payload_length: int
    file_offset: int


class WaveformReader:
    """wavepack 文件的随机访问读取器。

    用法::

        with WaveformReader("signals.w2dp") as r:
            block = r.read_rows(100, 116, [0, 8192, 16383, 16383])

    读取器是无缓存的：每次查询只触碰相关瓦片。同一读取对象在某次查询遇到
    局部损坏后，仍然可以查询其它未受影响的范围。
    """

    def __init__(self, path: os.PathLike | str):
        self._path = os.fspath(path)
        self._f = _CountingFile(open(self._path, "rb"))
        try:
            self._open()
        except BaseException:
            self._f.close()
            raise

    # -- 打开与公共结构校验 -------------------------------------------------

    def _read_exact(self, n: int, what: str, offset: int | None = None) -> bytes:
        if offset is not None:
            self._f.seek(offset)
        data = self._f.read(n)
        if len(data) != n:
            raise TruncatedFileError(
                f"{what} 被截断：位于字节 {self._f.tell() - len(data)}，"
                f"需要 {n} 字节，实际只有 {len(data)} 字节（文件 {self._path!r}）"
            )
        return data

    def _open(self) -> None:
        f = self._f
        f.seek(0, os.SEEK_END)
        file_size = f.tell()
        if file_size < _HEADER_PREFIX.size + 32 + _TRAILER_SIZE:
            raise HeaderError(f"文件过小，不可能是合法 W2DP 文件：{self._path!r}")

        # ---- 公共文件头 --------------------------------------------------
        f.seek(0)
        magic, json_len = _HEADER_PREFIX.unpack(
            self._read_exact(_HEADER_PREFIX.size, "文件头")
        )
        if magic != _MAGIC:
            raise HeaderError(
                f"魔数不匹配：期望 {_MAGIC!r}，实际 {magic!r}（文件 {self._path!r}）"
            )
        if json_len == 0 or json_len > _MAX_HEADER_JSON:
            raise HeaderError(f"文件头 JSON 长度非法：{json_len}")
        header_json = self._read_exact(json_len, "文件头 JSON")
        header_digest = self._read_exact(32, "文件头摘要")
        if not hmac.compare_digest(
            hashlib.sha256(header_json).digest(), header_digest
        ):
            raise HeaderError("文件头 SHA-256 校验失败，文件不可信")
        try:
            header = json.loads(header_json.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HeaderError(f"文件头 JSON 无法解析：{exc}") from exc

        required = {
            "format",
            "version",
            "nrows",
            "ncols",
            "tile_rows",
            "tile_cols",
            "dtype",
            "codec",
        }
        missing = required - header.keys()
        if missing:
            raise HeaderError(f"文件头缺少字段：{sorted(missing)}")
        if header["format"] != "W2DP" or header["version"] != _VERSION:
            raise HeaderError(
                f"不支持的格式/版本：{header.get('format')!r}/"
                f"{header.get('version')!r}"
            )
        int_fields = ("nrows", "ncols", "tile_rows", "tile_cols")
        for name in int_fields:
            if not isinstance(header[name], int) or header[name] < 1:
                raise HeaderError(f"文件头字段 {name} 非法：{header[name]!r}")
        try:
            dtype = np.dtype(header["dtype"])
        except TypeError as exc:
            raise HeaderError(f"文件头 dtype 无法解析：{header['dtype']!r}") from exc
        if dtype.kind not in _ALLOWED_KINDS or dtype.itemsize > 16:
            raise HeaderError(f"文件头 dtype 不受支持：{dtype!r}")
        codec = header["codec"]
        if codec not in ("zstd", "zlib"):
            raise HeaderError(f"文件头 codec 未知：{codec!r}")
        if codec == "zstd" and _zstd is None:
            raise HeaderError("文件使用 zstd 编码，但当前环境缺少 zstandard 包")

        self._header = header
        self._file_dtype = dtype  # 文件字节序，仅用于 frombuffer
        self._dtype = dtype.newbyteorder("=")  # 对外统一为本机字节序
        self._codec = codec
        self.nrows: int = header["nrows"]
        self.ncols: int = header["ncols"]
        self.tile_rows: int = header["tile_rows"]
        self.tile_cols: int = header["tile_cols"]
        self._nrt = (self.nrows + self.tile_rows - 1) // self.tile_rows
        self._nct = (self.ncols + self.tile_cols - 1) // self.tile_cols
        self._data_offset = _HEADER_PREFIX.size + json_len + 32

        # ---- 尾部与索引 --------------------------------------------------
        if file_size < _TRAILER_SIZE:
            raise TruncatedFileError("文件在尾部之前结束")
        trailer = self._read_exact(
            _TRAILER_SIZE, "尾部", offset=file_size - _TRAILER_SIZE
        )
        (
            idx_magic,
            index_len,
            index_digest,
            index_offset,
            end_magic,
        ) = _TRAILER.unpack(trailer)
        if idx_magic != _INDEX_MAGIC or end_magic != _END_MAGIC:
            raise HeaderError("尾部魔数不匹配，文件结构损坏")
        expected_index_len = self._nrt * self._nct * _INDEX_DTYPE.itemsize
        if index_len != expected_index_len:
            raise HeaderError(
                f"索引长度 {index_len} 与分块布局期望的 {expected_index_len} 不一致"
            )
        if index_offset < self._data_offset:
            raise HeaderError("索引偏移落在正文区之前，文件结构损坏")
        if index_offset + index_len + _TRAILER_SIZE != file_size:
            raise HeaderError(
                "索引/尾部位置与文件大小不一致，文件结构损坏："
                f"index_offset={index_offset}, index_len={index_len}, "
                f"file_size={file_size}"
            )
        index_bytes = self._read_exact(index_len, "索引", offset=index_offset)
        if not hmac.compare_digest(
            hashlib.sha256(index_bytes).digest(), index_digest
        ):
            raise HeaderError("索引 SHA-256 校验失败，文件不可信")

        index = np.frombuffer(index_bytes, dtype=_INDEX_DTYPE)
        self._index = index
        # 每条记录 = u32 长度 + payload + u32 CRC
        spans = index["compressed_length"].astype(np.uint64) + 8
        starts = np.empty(index.shape[0] + 1, dtype=np.uint64)
        starts[0] = 0
        np.cumsum(spans, out=starts[1:])
        if self._data_offset + int(starts[-1]) != index_offset:
            raise HeaderError(
                "正文区结束位置与索引偏移不一致，文件结构损坏："
                f"正文结束={self._data_offset + int(starts[-1])}, "
                f"index_offset={index_offset}"
            )
        self._starts = self._data_offset + starts[:-1]

        # 校验索引中的行列身份（索引本身受哈希保护，这一步同时拦截伪造文件）。
        self._validate_index_identities()
        self._open_bytes = self._f.bytes_read

    def _validate_index_identities(self) -> None:
        idx = self._index
        for k in range(idx.shape[0]):
            tr, tc = divmod(k, self._nct)
            er0 = tr * self.tile_rows
            ec0 = tc * self.tile_cols
            enr = min(self.tile_rows, self.nrows - er0)
            enc = min(self.tile_cols, self.ncols - ec0)
            r0, c0, nr, nc = idx[k]["r0"], idx[k]["c0"], idx[k]["nr"], idx[k]["nc"]
            if (r0, c0, nr, nc) != (er0, ec0, enr, enc):
                raise HeaderError(
                    f"索引第 {k} 项身份与布局不符："
                    f"期望行 {er0}:{er0 + enr} 列 {ec0}:{ec0 + enc}，"
                    f"实际行 {r0}:{r0 + nr} 列 {c0}:{c0 + nc}"
                )

    # -- 属性 ---------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nrows, self.ncols)

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def metadata(self) -> dict:
        meta = dict(self._header)
        meta["shape"] = (self.nrows, self.ncols)
        return meta

    @property
    def bytes_read(self) -> int:
        """该读取对象自打开以来累计从文件实际读入的字节数。"""
        return self._f.bytes_read

    @property
    def last_query_bytes(self) -> int:
        """最近一次 read_rows 期间从文件读入的字节数（不含打开阶段）。"""
        return getattr(self, "_last_query_bytes", 0)

    # -- 坐标校验 ------------------------------------------------------------

    def _validate_selection(
        self, start: int, stop: int, columns: Sequence[int]
    ) -> tuple[int, int, list[int]]:
        start = operator_index(start, "start")
        stop = operator_index(stop, "stop")
        if not (0 <= start <= stop <= self.nrows):
            raise InvalidCoordinatesError(
                f"行区间 [{start}, {stop}) 越界，合法范围为 [0, {self.nrows}]"
                "（半开区间）"
            )
        try:
            cols = [operator_index(c, "column") for c in columns]
        except TypeError as exc:
            raise InvalidCoordinatesError(f"列号必须是整数序列：{exc}") from exc
        for c in cols:
            if not 0 <= c < self.ncols:
                raise InvalidCoordinatesError(
                    f"列号 {c} 越界，合法范围为 [0, {self.ncols})"
                )
        return start, stop, cols

    # -- 瓦片读取（全部校验都在这里） ---------------------------------------

    def _tile_location(self, k: int) -> _TileLocation:
        entry = self._index[k]
        return _TileLocation(
            index=k,
            r0=int(entry["r0"]),
            c0=int(entry["c0"]),
            nr=int(entry["nr"]),
            nc=int(entry["nc"]),
            payload_length=int(entry["compressed_length"]),
            file_offset=int(self._starts[k]),
        )

    def _read_tile(self, k: int) -> np.ndarray:
        loc = self._tile_location(k)
        f = self._f

        # 1) 记录外层：长度字段必须与受哈希保护的索引一致，防止被导向别处。
        prefix = self._read_exact(
            _RECORD_PREFIX.size, "瓦片记录长度", offset=loc.file_offset
        )
        (on_disk_len,) = _RECORD_PREFIX.unpack(prefix)
        if on_disk_len != loc.payload_length:
            raise LocalDataError(
                f"瓦片 {k}（行 {loc.r0}:{loc.r0 + loc.nr}，"
                f"列 {loc.c0}:{loc.c0 + loc.nc}，文件字节 {loc.file_offset}）"
                f"记录长度损坏：索引期望 {loc.payload_length}，记录声称 {on_disk_len}"
            )
        if loc.payload_length < _MINI_HEADER_SIZE:
            raise LocalDataError(
                f"瓦片 {k}（文件字节 {loc.file_offset}）负载长度 "
                f"{loc.payload_length} 小于迷你头，记录损坏"
            )
        payload = self._read_exact(
            loc.payload_length, "瓦片负载", offset=loc.file_offset + 4
        )
        (stored_crc,) = _CRC32.unpack(
            self._read_exact(
                _CRC32.size, "瓦片 CRC", offset=loc.file_offset + 4 + loc.payload_length
            )
        )
        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if stored_crc != actual_crc:
            raise LocalDataError(
                f"瓦片 {k}（行 {loc.r0}:{loc.r0 + loc.nr}，"
                f"列 {loc.c0}:{loc.c0 + loc.nc}，文件字节 {loc.file_offset}）"
                f"CRC32 校验失败：存储 {stored_crc:#010x}，实际 {actual_crc:#010x}"
            )

        # 2) 迷你头：身份必须正好是该位置应有的瓦片。
        r0, c0, nr, nc, raw_len = _MINI_HEADER.unpack(payload[:_MINI_HEADER_SIZE])
        if (r0, c0, nr, nc) != (loc.r0, loc.c0, loc.nr, loc.nc):
            raise LocalDataError(
                f"瓦片身份校验失败：位置 {k}（文件字节 {loc.file_offset}）"
                f"期望行 {loc.r0}:{loc.r0 + loc.nr} 列 {loc.c0}:{loc.c0 + loc.nc}，"
                f"记录自称行 {r0}:{r0 + nr} 列 {c0}:{c0 + nc}——"
                "查询可能被损坏数据导向了另一处样本"
            )
        expected_raw = nr * nc * self._dtype.itemsize
        if raw_len != expected_raw:
            raise LocalDataError(
                f"瓦片 {k}（行 {r0}:{r0 + nr}，列 {c0}:{c0 + nc}）"
                f"原始长度字段 {raw_len} 与形状/dtype 期望的 {expected_raw} 不一致"
            )

        # 3) 解压：严格单帧、无尾随字节、输出长度精确（两种 codec 同构校验）。
        comp = payload[_MINI_HEADER_SIZE:]
        try:
            if self._codec == "zstd":
                dob = _zstd.ZstdDecompressor().decompressobj()
            else:
                dob = zlib.decompressobj()
            raw = dob.decompress(comp)
            if hasattr(dob, "flush"):
                raw += dob.flush()
            if getattr(dob, "unused_data", b""):
                raise LocalDataError(
                    f"瓦片 {k}（文件字节 {loc.file_offset}）"
                    f"{self._codec} 帧之后存在 {len(dob.unused_data)} 个越界字节"
                )
            if not getattr(dob, "eof", True):
                raise LocalDataError(
                    f"瓦片 {k}（文件字节 {loc.file_offset}）"
                    f"{self._codec} 流不完整"
                )
        except LocalDataError:
            raise
        except Exception as exc:  # zstd.ZstdError / zlib.error 等
            raise LocalDataError(
                f"瓦片 {k}（行 {r0}:{r0 + nr}，列 {c0}:{c0 + nc}，"
                f"文件字节 {loc.file_offset}）解码失败：{exc}"
            ) from exc
        if len(raw) != raw_len:
            raise LocalDataError(
                f"瓦片 {k} 解压长度 {len(raw)} 与期望 {raw_len} 不一致"
            )

        # 4) 形状重建（元素数量由身份字段固定，不会越界）。
        tile = np.frombuffer(raw, dtype=self._file_dtype).reshape(nr, nc)
        if tile.dtype.byteorder != self._dtype.byteorder and tile.dtype.itemsize > 1:
            # astype 按源 dtype 的字节序标记正确转换到本机字节序
            tile = tile.astype(self._dtype)
        return tile

    # -- 公共查询接口 --------------------------------------------------------

    def read_rows(
        self, start: int, stop: int, columns: Iterable[int]
    ) -> np.ndarray:
        """读取行区间 ``[start, stop)`` 与给定列号交叉处的数据。

        - 半开行区间；``start == stop`` 返回形状 ``(0, len(columns))`` 的空数组。
        - 列号可重复、可任意排序，输出严格保留请求中的顺序与重复。
        - 非法坐标抛出 :class:`InvalidCoordinatesError`。
        - 触及的瓦片损坏时抛出 :class:`LocalDataError`，其它范围仍可继续读取。
        """
        before = self._f.bytes_read
        try:
            start, stop, cols = self._validate_selection(start, stop, columns)
            nrows = stop - start
            out = np.empty((nrows, len(cols)), dtype=self._dtype)
            if nrows == 0 or len(cols) == 0:
                return out

            # 按列瓦片分组，每个列瓦片只读一次，同时保留请求侧的列顺序/重复。
            col_groups: dict[int, list[tuple[int, int]]] = {}
            for out_pos, c in enumerate(cols):
                tc = c // self.tile_cols
                local_c = c - tc * self.tile_cols
                col_groups.setdefault(tc, []).append((out_pos, local_c))

            tr0 = start // self.tile_rows
            tr1 = (stop + self.tile_rows - 1) // self.tile_rows
            for tr in range(tr0, tr1):
                r0 = tr * self.tile_rows
                local_r0 = max(start, r0) - r0
                local_r1 = min(stop, r0 + self.tile_rows) - r0
                out_r0 = max(start, r0) - start
                out_r1 = out_r0 + (local_r1 - local_r0)
                for tc, wanted in col_groups.items():
                    k = tr * self._nct + tc
                    tile = self._read_tile(k)
                    local_cols = [lc for _, lc in wanted]
                    block = tile[local_r0:local_r1, local_cols]
                    out_positions = [pos for pos, _ in wanted]
                    out[out_r0:out_r1, out_positions] = block
            return out
        finally:
            self._last_query_bytes = self._f.bytes_read - before

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "WaveformReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def operator_index(value, what: str) -> int:
    try:
        return int(value) if isinstance(value, np.integer) else value.__index__()
    except AttributeError:
        raise InvalidCoordinatesError(
            f"{what} 必须是整数，收到 {type(value).__name__}"
        ) from None
    except TypeError as exc:
        raise InvalidCoordinatesError(f"{what} 非法：{exc}") from exc


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def read_waveform(
    path: os.PathLike | str,
    start: int,
    stop: int,
    columns: Iterable[int],
) -> np.ndarray:
    """打开文件、执行一次查询并关闭，返回选择结果。"""
    with WaveformReader(path) as reader:
        return reader.read_rows(start, stop, columns)


def load_metadata(path: os.PathLike | str) -> dict:
    """只读取并校验公共文件头，返回元数据，不加载任何瓦片。"""
    with WaveformReader(path) as reader:
        return reader.metadata


def joblib_dump(obj, path, *, compress=("zlib", 3), **kwargs):
    """普通 joblib 持久化接口的薄封装，保持原有用法可用。"""
    import joblib

    return joblib.dump(obj, path, compress=compress, **kwargs)


def joblib_load(path, **kwargs):
    """普通 joblib 持久化接口的薄封装。"""
    import joblib

    return joblib.load(path, **kwargs)
