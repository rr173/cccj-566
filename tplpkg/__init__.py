"""tplpkg — 校准模板与命名视图的二进制打包/导入。

设计要点
========

* 一个包 = 页对齐头部 + 原始 int32 负载 + 校验尾部。头部记录模板名、版本、
  负载 CRC32、每个命名视图的 (offset, length, stride)（元素单位，步长可为负）。
* 导入时先完整解析头部并做越界检查，再流式校验整个负载的 CRC32，全部通过后
  才把包复制进接收端存储并原子更新清单。坏包不会留下任何部分状态。
* 工作副本通过对同一文件做独立的 MAP_PRIVATE 映射获得：未写页与模板文件共享
  页缓存，写入时内核按页复制（copy-on-write）。因此多个副本互不影响，也不会
  改动模板；同一副本内的重叠视图建在同一块映射上，写入彼此立即可见。
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import zlib
from dataclasses import dataclass
from typing import Dict, Mapping, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# 常量与异常
# ---------------------------------------------------------------------------

MAGIC = b"TPLPKG01"
FOOTER_MAGIC = b"TPLEND01"
PAGE_SIZE = 4096
IO_CHUNK = 1 << 20  # 1 MiB，流式读写块大小
DTYPE_CODE = ord("i")  # 仅支持小端 int32
ITEMSIZE = 4
FOOTER_LEN = 20  # 8s + I + Q


def _fsync_dir(path: str) -> None:
    """fsync 目录，保证其中文件的 rename/unlink 落盘。"""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

_PREFIX = struct.Struct("<8sIQIIBHHI")
# magic(8s) header_len(I) element_count(Q) payload_crc32(I)
# itemsize(I) dtype(B) name_len(H) version_len(H) view_count(I)
_ENTRY_HEAD = struct.Struct("<HQQq")  # name_len(H) offset(Q) length(Q) stride(q)
_FOOTER = struct.Struct("<8sIQ")


class PackageError(Exception):
    """本模块所有异常的基类。"""


class BadPackageError(PackageError):
    """包被截断、无法解码、CRC 不符或包含越界视图。"""


class InvalidPackageError(PackageError):
    """包本身合法，但与调用者指定的模板名/版本/dtype 不匹配。"""


class DuplicateVersionError(PackageError):
    """同名同版本的合法包已经确认导入过。"""


class UnknownTemplateError(PackageError):
    """请求的模板名或版本在接收端不存在。"""


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

ViewSpec = Tuple[int, int, int]  # (offset, length, stride)，均以元素为单位


@dataclass(frozen=True)
class TemplateInfo:
    """一个已确认版本的元数据（不含数据本体）。"""

    name: str
    version: str
    element_count: int
    itemsize: int
    payload_crc32: int
    payload_offset: int
    payload_size: int
    views: Dict[str, ViewSpec]

    @property
    def dtype(self) -> np.dtype:
        return np.dtype("<i4")


# ---------------------------------------------------------------------------
# 视图规格推导与边界检查
# ---------------------------------------------------------------------------

def view_spec_from_array(template: np.ndarray, view: np.ndarray) -> ViewSpec:
    """从一个基于 template 的 NumPy 视图推导 (offset, length, stride)。

    视图必须是一维、dtype 与模板一致、且与模板共享同一块存储。
    """
    if template.dtype != view.dtype:
        raise InvalidPackageError("视图 dtype 与模板不一致")
    if view.ndim != 1:
        raise InvalidPackageError("仅支持一维视图")
    t_base = template if template.base is None else template.base
    v_root = view
    while v_root.base is not None:
        v_root = v_root.base
    if v_root is not t_base:
        raise InvalidPackageError("视图与模板不共享存储")

    t_addr = template.__array_interface__["data"][0]
    v_addr = view.__array_interface__["data"][0]
    byte_offset = v_addr - t_addr
    if byte_offset < 0 or byte_offset % template.itemsize != 0:
        raise InvalidPackageError("无法从视图推导整数元素偏移")
    offset = byte_offset // template.itemsize
    stride = view.strides[0] // template.itemsize
    if view.strides[0] % template.itemsize != 0 or stride == 0:
        raise InvalidPackageError("视图步长必须是非零的元素整数倍")
    return offset, int(view.size), int(stride)


def _check_view(name: str, spec: ViewSpec, element_count: int,
                template_name: str) -> None:
    offset, length, stride = spec
    if not isinstance(offset, int) or not isinstance(length, int) \
            or not isinstance(stride, int):
        raise BadPackageError(
            f"模板 {template_name!r} 的视图 {name!r} 字段不是整数")
    if length < 0 or stride == 0:
        raise BadPackageError(
            f"模板 {template_name!r} 的视图 {name!r} 非法："
            f"length={length}, stride={stride}")
    if length == 0:
        if not (0 <= offset <= element_count):
            raise BadPackageError(
                f"模板 {template_name!r} 的视图 {name!r} 越界："
                f"offset={offset}，模板长度={element_count}")
        return
    first = offset
    last = offset + (length - 1) * stride
    lo, hi = min(first, last), max(first, last)
    if lo < 0 or hi >= element_count or not (0 <= offset < element_count):
        raise BadPackageError(
            f"模板 {template_name!r} 的视图 {name!r} 越界："
            f"offset={offset}, length={length}, stride={stride}，"
            f"模板长度={element_count}")


def _normalize_views(template: np.ndarray,
                     views: Mapping[str, Union[np.ndarray, ViewSpec]],
                     template_name: str = "<待打包模板>"
                     ) -> Dict[str, ViewSpec]:
    result: Dict[str, ViewSpec] = {}
    for name, v in views.items():
        if not isinstance(name, str) or not name:
            raise InvalidPackageError("视图名必须是非空字符串")
        if name in result:
            raise InvalidPackageError(f"视图名重复：{name!r}")
        if isinstance(v, np.ndarray):
            spec = view_spec_from_array(template, v)
        else:
            spec = (int(v[0]), int(v[1]), int(v[2]))
        _check_view(name, spec, template.size, template_name)
        result[name] = spec
    return result


# ---------------------------------------------------------------------------
# 打包
# ---------------------------------------------------------------------------

def _build_header(name: str, version: str, element_count: int,
                  payload_crc32: int, views: Mapping[str, ViewSpec]) -> bytes:
    name_b = name.encode("utf-8")
    ver_b = str(version).encode("utf-8")
    if not name_b or not ver_b:
        raise InvalidPackageError("模板名和版本都不能为空")
    if len(name_b) > 0xFFFF or len(ver_b) > 0xFFFF:
        raise InvalidPackageError("模板名或版本过长")

    body = b""
    for vname, (offset, length, stride) in views.items():
        vn = vname.encode("utf-8")
        if len(vn) > 0xFFFF:
            raise InvalidPackageError(f"视图名过长：{vname!r}")
        body += _ENTRY_HEAD.pack(len(vn), offset, length, stride) + vn

    prefix_wo_len = _PREFIX.pack(
        MAGIC, 0, element_count, payload_crc32, ITEMSIZE, DTYPE_CODE,
        len(name_b), len(ver_b), len(views))
    blob = prefix_wo_len + name_b + ver_b + body
    header_len = len(blob)
    blob = _PREFIX.pack(
        MAGIC, header_len, element_count, payload_crc32, ITEMSIZE,
        DTYPE_CODE, len(name_b), len(ver_b), len(views)
    ) + blob[_PREFIX.size:]
    pad = (-header_len) % PAGE_SIZE
    return blob + b"\x00" * pad


def crc32_array(arr: np.ndarray) -> int:
    """分块计算一维数组原始字节的 CRC32，避免大临时对象。"""
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    crc = 0
    view = arr.view(np.uint8).reshape(-1)
    for start in range(0, view.size, IO_CHUNK):
        crc = zlib.crc32(bytes(view[start:start + IO_CHUNK]), crc)
    return crc & 0xFFFFFFFF


def build_package(path: str, name: str, version: str,
                  template: np.ndarray,
                  views: Mapping[str, Union[np.ndarray, ViewSpec]]) -> None:
    """把模板和命名视图打成二进制包写入 path。

    parameters
    ----------
    template : 一维 C 连续的 int32 数组。
    views    : 视图名 -> NumPy 视图（与 template 共享存储）或
               (offset, length, stride) 元素单位规格，stride 可为负。
    """
    if template.dtype != np.dtype("<i4") and template.dtype != np.dtype("int32"):
        raise InvalidPackageError("仅支持 int32 模板")
    if template.ndim != 1 or not template.flags["C_CONTIGUOUS"]:
        raise InvalidPackageError("模板必须是一维 C 连续数组")

    name_b = name.encode("utf-8")
    ver_b = str(version).encode("utf-8")
    if not name_b or not ver_b:
        raise InvalidPackageError("模板名和版本都不能为空")

    spec_views = _normalize_views(template, views, template_name=name)
    element_count = int(template.size)
    payload_size = element_count * ITEMSIZE
    crc = crc32_array(template)

    header = _build_header(name, version, element_count, crc, spec_views)
    payload_offset = len(header)
    assert payload_offset % PAGE_SIZE == 0

    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(header)
            byte_view = template.view(np.uint8).reshape(-1)
            for start in range(0, byte_view.size, IO_CHUNK):
                fh.write(bytes(byte_view[start:start + IO_CHUNK]))
            fh.write(_FOOTER.pack(FOOTER_MAGIC, crc, payload_size))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ---------------------------------------------------------------------------
# 头部解析与整包校验
# ---------------------------------------------------------------------------

def _parse_header(path: str, expect_name, expect_version):
    size = os.path.getsize(path)
    if size < _PREFIX.size:
        raise BadPackageError(
            f"包 {path!r} 被截断：连固定头部都不完整"
            f"（{size} < {_PREFIX.size} 字节），模板名未知")
    with open(path, "rb") as fh:
        prefix = fh.read(_PREFIX.size)
        (magic, header_len, element_count, payload_crc, itemsize,
         dtype_code, nlen, vlen, view_count) = _PREFIX.unpack(prefix)
        if magic != MAGIC:
            raise BadPackageError(
                f"包 {path!r} 魔数错误、无法解码，模板名未知")
        if header_len < _PREFIX.size or header_len > size:
            raise BadPackageError(
                f"包 {path!r} 头部长度字段损坏或包被截断，模板名未知")
        rest = fh.read(header_len - _PREFIX.size)
        if len(rest) != header_len - _PREFIX.size:
            raise BadPackageError(
                f"包 {path!r} 头部被截断，模板名未知")

    pos = 0
    name_b = rest[pos:pos + nlen]; pos += nlen
    ver_b = rest[pos:pos + vlen]; pos += vlen
    try:
        tname = name_b.decode("utf-8")
        tversion = ver_b.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BadPackageError(
            f"包 {path!r} 的模板名/版本无法解码：{exc}") from exc
    if not tname or not tversion:
        raise BadPackageError(f"包 {path!r} 的模板名或版本为空")

    if expect_name is not None and tname != expect_name:
        raise InvalidPackageError(
            f"模板名不匹配：包内为 {tname!r}，调用者要求 {expect_name!r}")
    if expect_version is not None and tversion != str(expect_version):
        raise InvalidPackageError(
            f"模板 {tname!r} 版本不匹配：包内为 {tversion!r}，"
            f"调用者要求 {expect_version!r}")
    if dtype_code != DTYPE_CODE or itemsize != ITEMSIZE:
        raise BadPackageError(
            f"模板 {tname!r} 的 dtype 不受支持"
            f"（dtype 码={dtype_code}, itemsize={itemsize}，仅支持 int32）")

    views: Dict[str, ViewSpec] = {}
    for _ in range(view_count):
        if pos + _ENTRY_HEAD.size > len(rest):
            raise BadPackageError(
                f"模板 {tname!r} 的视图表被截断")
        vn_len, offset, length, stride = _ENTRY_HEAD.unpack(
            rest[pos:pos + _ENTRY_HEAD.size])
        pos += _ENTRY_HEAD.size
        if pos + vn_len > len(rest):
            raise BadPackageError(
                f"模板 {tname!r} 的视图名被截断")
        try:
            vname = rest[pos:pos + vn_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BadPackageError(
                f"模板 {tname!r} 含无法解码的视图名：{exc}") from exc
        pos += vn_len
        if not vname or vname in views:
            raise BadPackageError(
                f"模板 {tname!r} 含空名或重名视图：{vname!r}")
        spec = (offset, length, stride)
        _check_view(vname, spec, element_count, tname)
        views[vname] = spec
    if pos != len(rest):
        raise BadPackageError(
            f"模板 {tname!r} 的头部存在无法解码的尾随字节")

    payload_size = element_count * itemsize
    payload_offset = (header_len + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
    expected_size = payload_offset + payload_size + FOOTER_LEN
    if size < expected_size:
        raise BadPackageError(
            f"模板 {tname!r}（版本 {tversion}）的包被截断："
            f"实际 {size} 字节，至少需要 {expected_size} 字节")
    if size != expected_size:
        raise BadPackageError(
            f"模板 {tname!r}（版本 {tversion}）的包长度异常、"
            f"存在无法解码的尾随数据：{size} != {expected_size}")

    info = TemplateInfo(
        name=tname, version=tversion, element_count=element_count,
        itemsize=itemsize, payload_crc32=payload_crc,
        payload_offset=payload_offset, payload_size=payload_size,
        views=views)
    return info


def _verify_payload(path: str, info: TemplateInfo) -> None:
    """流式校验尾部与负载 CRC32（读取缓冲固定 1 MiB，不物化整个负载）。"""
    with open(path, "rb") as fh:
        fh.seek(info.payload_offset + info.payload_size)
        footer = fh.read(FOOTER_LEN)
        if len(footer) != FOOTER_LEN:
            raise BadPackageError(
                f"模板 {info.name!r}（版本 {info.version}）尾部被截断")
        fmagic, fcrc, fsize = _FOOTER.unpack(footer)
        if fmagic != FOOTER_MAGIC:
            raise BadPackageError(
                f"模板 {info.name!r}（版本 {info.version}）尾部魔数错误、"
                f"包无法解码")
        if fsize != info.payload_size:
            raise BadPackageError(
                f"模板 {info.name!r}（版本 {info.version}）尾部记录的负载"
                f"大小 {fsize} 与头部 {info.payload_size} 不一致")

        fh.seek(info.payload_offset)
        crc = 0
        remaining = info.payload_size
        while remaining:
            chunk = fh.read(min(IO_CHUNK, remaining))
            if not chunk:
                raise BadPackageError(
                    f"模板 {info.name!r}（版本 {info.version}）负载被截断")
            crc = zlib.crc32(chunk, crc)
            remaining -= len(chunk)
        crc &= 0xFFFFFFFF
        if crc != info.payload_crc32:
            raise BadPackageError(
                f"模板 {info.name!r}（版本 {info.version}）负载 CRC32 校验"
                f"失败：数据已损坏（头部 {info.payload_crc32:#010x}，"
                f"实际 {crc:#010x}）")
        if fcrc != crc:
            raise BadPackageError(
                f"模板 {info.name!r}（版本 {info.version}）尾部 CRC32 与"
                f"负载不一致（尾部 {fcrc:#010x}，实际 {crc:#010x}）")


def inspect_package(path: str, expect_name=None,
                    expect_version=None) -> TemplateInfo:
    """只解析并校验一个包，不登记、不复制。供诊断使用。"""
    info = _parse_header(path, expect_name, expect_version)
    _verify_payload(path, info)
    return info


# ---------------------------------------------------------------------------
# 接收端
# ---------------------------------------------------------------------------

class WorkingCopy:
    """一个模板版本的独立工作副本。

    所有数组都建在同一块 MAP_PRIVATE 映射上：重叠视图共享同一逻辑元素，
    写入彼此立即可见；副本之间以及副本与模板文件之间由内核按页 COW 隔离。
    """

    def __init__(self, package_path: str, info: TemplateInfo):
        self._info = info
        self._closed = False
        self._fd = -1
        self._mm = None
        if info.payload_size == 0:
            # 空模板无法建立 mmap，直接给出零长数组（副本隔离对空数据无意义）。
            self.template = np.empty(0, dtype=info.dtype)
            self.views = {vname: self.template[:]
                          for vname in info.views}
            return
        self._fd = os.open(package_path, os.O_RDONLY)
        try:
            self._mm = mmap.mmap(
                self._fd, info.payload_size,
                flags=mmap.MAP_PRIVATE,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                offset=info.payload_offset)
        finally:
            os.close(self._fd)
            self._fd = -1

        self.template = np.ndarray(
            shape=(info.element_count,), dtype=info.dtype,
            buffer=self._mm, offset=0, order="C")
        self.views: Dict[str, np.ndarray] = {}
        for vname, (offset, length, stride) in info.views.items():
            self.views[vname] = self._make_view(offset, length, stride)

    def _make_view(self, offset: int, length: int,
                   stride: int) -> np.ndarray:
        if length == 0:
            # 零长视图的字节偏移可能恰好落在映射末尾，改用切片构造。
            return self.template[offset:offset]
        return np.ndarray(
            shape=(length,), dtype=self._info.dtype, buffer=self._mm,
            offset=offset * ITEMSIZE, strides=(stride * ITEMSIZE,))

    @property
    def info(self) -> TemplateInfo:
        return self._info

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.views.clear()
        self.template = None  # type: ignore[assignment]
        if self._mm is not None:
            self._mm.close()
            self._mm = None

    def __enter__(self) -> "WorkingCopy":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class TemplateReceiver:
    """接收端：按 (模板名, 版本) 导入、登记并打开工作副本。"""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self._store = os.path.join(self.root, "store")
        self._manifest_path = os.path.join(self.root, "manifest.json")
        os.makedirs(self._store, exist_ok=True)
        self._manifest: Dict[str, Dict[str, dict]] = self._load_manifest()

    # -- 持久化 ----------------------------------------------------------

    def _load_manifest(self) -> Dict[str, Dict[str, dict]]:
        if not os.path.exists(self._manifest_path):
            return {}
        with open(self._manifest_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        for versions in data.values():
            for entry in versions.values():
                entry["views"] = {
                    k: tuple(v) for k, v in entry["views"].items()}
        return data

    def _save_manifest(self) -> None:
        tmp = self._manifest_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self._manifest, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._manifest_path)
        _fsync_dir(self.root)

    def _dest_dir(self, name: str, version: str) -> str:
        return os.path.join(self._store, name, str(version))

    def _entry_to_info(self, name: str, version: str,
                       entry: dict) -> TemplateInfo:
        return TemplateInfo(
            name=name, version=version,
            element_count=entry["element_count"],
            itemsize=entry["itemsize"],
            payload_crc32=entry["payload_crc32"],
            payload_offset=entry["payload_offset"],
            payload_size=entry["payload_size"],
            views=dict(entry["views"]))

    # -- 导入 ------------------------------------------------------------

    def import_package(self, path: str, expect_name=None,
                       expect_version=None) -> TemplateInfo:
        """校验并导入一个包。

        任何校验失败都抛出 :class:`BadPackageError` /
        :class:`InvalidPackageError`，且接收端状态不变；同一接收端可继续
        导入后续合法包。同版本合法包已存在时抛
        :class:`DuplicateVersionError` 并保留已确认版本。
        """
        # 先完整解析+校验，期间不修改任何接收端状态。
        info = _parse_header(path, expect_name, expect_version)
        # 先做全量校验：即使版本已存在，坏包也必须按坏包报错。
        _verify_payload(path, info)
        existing = self._manifest.get(info.name, {}).get(info.version)
        if existing is not None:
            raise DuplicateVersionError(
                f"模板 {info.name!r} 版本 {info.version!r} 已存在，"
                f"拒绝重复导入（已确认版本保持不变）")

        dest_dir = self._dest_dir(info.name, info.version)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, "package.tpl")
        tmp = dest + ".copying"
        try:
            # 分块复制，读写缓冲各自固定 1 MiB，不把 128 MiB 整体读进内存。
            with open(path, "rb") as src, open(tmp, "wb") as out:
                while True:
                    chunk = src.read(IO_CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            if os.path.getsize(tmp) != \
                    info.payload_offset + info.payload_size + FOOTER_LEN:
                raise BadPackageError(
                    f"模板 {info.name!r}（版本 {info.version}）复制后大小"
                    f"异常，已放弃导入")
            os.replace(tmp, dest)
            _fsync_dir(dest_dir)

            entry = {
                "element_count": info.element_count,
                "itemsize": info.itemsize,
                "payload_crc32": info.payload_crc32,
                "payload_offset": info.payload_offset,
                "payload_size": info.payload_size,
                "views": {k: list(v) for k, v in info.views.items()},
            }
            self._manifest.setdefault(info.name, {})[info.version] = entry
            self._save_manifest()
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return info

    # -- 查询与打开副本 --------------------------------------------------

    def list_templates(self) -> Dict[str, list]:
        return {name: sorted(versions) for name, versions
                in self._manifest.items()}

    def get_info(self, name: str, version) -> TemplateInfo:
        version = str(version)
        try:
            entry = self._manifest[name][version]
        except KeyError:
            raise UnknownTemplateError(
                f"模板 {name!r} 版本 {version!r} 未导入") from None
        return self._entry_to_info(name, version, entry)

    def open_copy(self, name: str, version) -> WorkingCopy:
        """打开一个独立工作副本；可对同一版本反复调用得到多个副本。"""
        info = self.get_info(name, version)
        package_path = os.path.join(
            self._dest_dir(name, info.version), "package.tpl")
        if not os.path.exists(package_path):
            raise UnknownTemplateError(
                f"模板 {name!r} 版本 {info.version} 的包文件缺失")
        return WorkingCopy(package_path, info)

__all__ = [
    "PackageError", "BadPackageError", "InvalidPackageError",
    "DuplicateVersionError", "UnknownTemplateError",
    "TemplateInfo", "WorkingCopy", "TemplateReceiver",
    "build_package", "inspect_package", "view_spec_from_array",
    "crc32_array",
]
