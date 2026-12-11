"""额外攻击向量：伪造压缩流、非法帧、路径错误、重复关闭。"""
import hashlib
import os
import struct
import sys
import zlib

sys.path.insert(0, "/home/node/.local/lib/python3.11/site-packages")
sys.path.insert(0, "/workspace/wavepack")
import numpy as np
import wavepack as wp

DATA = "/workspace/work/data"
os.makedirs(DATA, exist_ok=True)
rng = np.random.default_rng(99)
arr = rng.integers(-100, 100, size=(128, 64), dtype=np.int32)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def forge_stream(codec, fake_payload_tail):
    """迷你头正确、索引与记录长度自洽、CRC 有效，但压缩体是非法流。

    需要连同受哈希保护的索引一起重写，代表攻击者完全控制文件内容的情形。
    """
    p = os.path.join(DATA, f"forge_{codec}.w2dp")
    if os.path.exists(p):
        os.remove(p)
    wp.write_waveform(p, arr, codec=codec, tile_rows=32, tile_cols=16)
    with open(p, "r+b") as f:
        # 读尾部定位索引
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(size - 64)
        _, ilen, idigest, ioff, _ = wp._TRAILER.unpack(f.read(64))
        f.seek(ioff)
        index = np.frombuffer(f.read(ilen), dtype=wp._INDEX_DTYPE).copy()
        # 取瓦片 0 的位置，构造伪造负载
        entry = index[0]
        r0, c0, nr, nc = int(entry["r0"]), int(entry["c0"]), int(entry["nr"]), int(entry["nc"])
        mini = struct.pack("<IIHHI", r0, c0, nr, nc, nr * nc * 4)
        payload = mini + fake_payload_tail
        rec_off = 190  # 瓦片 0 紧跟文件头（小文件头长度固定时成立）
        # 找到瓦片 0 的真实偏移更稳妥：由 data_offset 推导
        f.seek(0)
        _, jlen = wp._HEADER_PREFIX.unpack(f.read(8))
        rec_off = 8 + jlen + 32
        f.seek(rec_off)
        f.write(struct.pack("<I", len(payload)))
        f.write(payload)
        f.write(struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF))
        # 重写索引条目及后续瓦片偏移不变（新负载更短，空隙由后续记录填充会错位，
        # 因此这里直接把整份正文重排：只替换瓦片0，其余原样搬移）
        f.seek(rec_off)
        rest_start = rec_off + 4 + int(entry["compressed_length"]) + 4
        f.seek(rest_start)
        rest = f.read(ioff - rest_start)
        f.seek(rec_off)
        f.truncate(rec_off)
        f.write(struct.pack("<I", len(payload)))
        f.write(payload)
        f.write(struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF))
        f.write(rest)
        new_ioff = f.tell()
        index[0]["compressed_length"] = len(payload)
        ib = index.tobytes()
        f.write(ib)
        f.write(wp._TRAILER.pack(wp._INDEX_MAGIC, len(ib),
                                 hashlib.sha256(ib).digest(),
                                 new_ioff, wp._END_MAGIC))
    with wp.WaveformReader(p) as r:
        try:
            r.read_rows(0, 5, [0])
        except wp.LocalDataError as e:
            check("解码失败" in str(e), f"{codec} 非法压缩流报解码错误: {e}")
        else:
            raise AssertionError(f"{codec} 非法流未被发现")
        # 同对象其它瓦片正常
        g = r.read_rows(32, 40, [0])
        check(np.array_equal(g, arr[32:40][:, [0]]), f"{codec} 错误后其它范围可读")
    os.remove(p)


print("== 伪造压缩流 ==")
forge_stream("zstd", b"this is definitely not a zstd frame" * 4)
forge_stream("zlib", b"this is definitely not a zlib stream" * 4)

print("== 截断的合法流 ==")
p = os.path.join(DATA, "trunc_stream.w2dp")
wp.write_waveform(p, arr, codec="zlib", tile_rows=32, tile_cols=16)
with open(p, "r+b") as f:
    f.seek(0, os.SEEK_END)
    size = f.tell()
    f.seek(size - 64)
    _, ilen, _, ioff, _ = wp._TRAILER.unpack(f.read(64))
    f.seek(ioff)
    index = np.frombuffer(f.read(ilen), dtype=wp._INDEX_DTYPE).copy()
    f.seek(0)
    _, jlen = wp._HEADER_PREFIX.unpack(f.read(8))
    rec0 = 8 + jlen + 32
    entry = index[0]
    body_start = rec0 + 4 + int(entry["compressed_length"]) + 4
    f.seek(rec0 + 4)
    old_payload = f.read(int(entry["compressed_length"]))
    mini, good = old_payload[:16], old_payload[16:]
    cut = good[: len(good) // 2]  # 合法 zlib 前缀但流不完整
    payload = mini + cut
    f.seek(body_start)
    rest = f.read(ioff - body_start)
    f.seek(rec0)
    f.truncate(rec0)
    f.write(struct.pack("<I", len(payload)))
    f.write(payload)
    f.write(struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF))
    f.write(rest)
    new_ioff = f.tell()
    index[0]["compressed_length"] = len(payload)
    ib = index.tobytes()
    f.write(ib)
    f.write(wp._TRAILER.pack(wp._INDEX_MAGIC, len(ib),
                             hashlib.sha256(ib).digest(),
                             new_ioff, wp._END_MAGIC))
with wp.WaveformReader(p) as r:
    try:
        r.read_rows(0, 5, [0])
    except wp.LocalDataError as e:
        check(True, f"截断流明确报错: {e}")
    else:
        raise AssertionError("截断流未被发现")
    g = r.read_rows(32, 40, [0])
    check(np.array_equal(g, arr[32:40][:, [0]]), "截断流错误后其它范围可读")
os.remove(p)

print("== zstd 帧尾随垃圾字节（合法帧 + 越界数据）==")
p = os.path.join(DATA, "trail.w2dp")
wp.write_waveform(p, arr, codec="zstd", tile_rows=32, tile_cols=16)
with open(p, "r+b") as f:
    f.seek(0, os.SEEK_END)
    size = f.tell()
    f.seek(size - 64)
    _, ilen, _, ioff, _ = wp._TRAILER.unpack(f.read(64))
    f.seek(ioff)
    index = np.frombuffer(f.read(ilen), dtype=wp._INDEX_DTYPE).copy()
    f.seek(0)
    _, jlen = wp._HEADER_PREFIX.unpack(f.read(8))
    rec0 = 8 + jlen + 32
    entry = index[0]
    old_pl = int(entry["compressed_length"])
    f.seek(rec0 + 4)
    payload = f.read(old_pl) + b"GARBAGE_TRAILING_BYTES"
    body_start = rec0 + 4 + old_pl + 4
    f.seek(body_start)
    rest = f.read(ioff - body_start)
    f.seek(rec0)
    f.truncate(rec0)
    f.write(struct.pack("<I", len(payload)))
    f.write(payload)
    f.write(struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF))
    f.write(rest)
    new_ioff = f.tell()
    index[0]["compressed_length"] = len(payload)
    ib = index.tobytes()
    f.write(ib)
    f.write(wp._TRAILER.pack(wp._INDEX_MAGIC, len(ib),
                             hashlib.sha256(ib).digest(),
                             new_ioff, wp._END_MAGIC))
with wp.WaveformReader(p) as r:
    try:
        r.read_rows(0, 5, [0])
    except wp.LocalDataError as e:
        check(True, f"zstd 尾随字节明确报错: {e}")
    else:
        raise AssertionError("zstd 尾随字节未被发现")
os.remove(p)

print("== 路径与生命周期 ==")
try:
    wp.WaveformReader("/nonexistent/path/x.w2dp")
except FileNotFoundError:
    check(True, "不存在的文件抛 FileNotFoundError")
p = os.path.join(DATA, "life.w2dp")
wp.write_waveform(p, arr)
r = wp.WaveformReader(p)
r.close()
r.close()  # 幂等
check(True, "重复 close 不报错")
with wp.WaveformReader(p) as r:
    check(r.read_rows(0, 1, [0]).shape == (1, 1), "上下文管理器正常")
os.remove(p)

print("\n额外攻击向量测试全部通过 ✔")
