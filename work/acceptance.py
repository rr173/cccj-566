"""代表性数据的完整验收（写入、压缩率、读取上限、损坏隔离）。"""
import os
import shutil
import sys

sys.path.insert(0, "/home/node/.local/lib/python3.11/site-packages")
sys.path.insert(0, "/workspace/wavepack")
import numpy as np
import wavepack as wp

DATA = "/workspace/work/data"
NPY = os.path.join(DATA, "representative.npy")
W2DP = os.path.join(DATA, "representative.w2dp")
CORRUPT = os.path.join(DATA, "representative_corrupt.w2dp")

arr = np.load(NPY)
print(f"原数组: {arr.shape} {arr.dtype} {arr.nbytes/2**20:.1f} MiB")

# --- 写入 ---------------------------------------------------------------
if os.path.exists(W2DP):
    os.remove(W2DP)
wp.write_waveform(W2DP, arr)  # 默认 tile 32x256, zstd-3
fsize = os.path.getsize(W2DP)
print(f"成品:   {fsize/2**20:.3f} MiB，压缩比 {arr.nbytes/fsize:.1f}x，"
      f"占原数组 {100*fsize/arr.nbytes:.2f}%（要求 < 50%）")
assert fsize < arr.nbytes / 2, "成品必须小于原数组一半"

# 四个列位置：两端 + 中间
cols = [0, 8191, 8192, 16383]


def run_case(tag, start, stop, path=W2DP):
    with wp.WaveformReader(path) as r:
        total_open = r.bytes_read
        got = r.read_rows(start, stop, cols)
        query_bytes = r.last_query_bytes
        total = r.bytes_read
    expect = arr[start:stop][:, cols]
    assert got.shape == (stop - start, 4), got.shape
    assert got.dtype == arr.dtype
    assert np.array_equal(got, expect), f"{tag} 数据不一致"
    print(f"[{tag}] 行 {start}:{stop} 列 {cols}: 数值一致；"
          f"打开读入 {total_open/2**10:.1f} KiB，查询读入 {query_bytes/2**10:.1f} KiB，"
          f"累计 {total/2**20:.4f} MiB（上限 4 MiB）")
    assert total <= 4 * 2**20, f"{tag} 超过 4 MiB 读取上限"
    return total


# 头部相邻 16 行
run_case("头部", 0, 16)
# 尾部相邻 16 行
run_case("尾部", 4080, 4096)
# 中间一个区间
run_case("中部", 2000, 2016)
# 重复列 + 乱序
with wp.WaveformReader(W2DP) as r:
    g = r.read_rows(10, 26, [16383, 0, 16383, 8192])
    assert np.array_equal(g, arr[10:26][:, [16383, 0, 16383, 8192]])
    print("[列顺序] 乱序/重复列与 numpy 花式索引一致")

# --- 损坏隔离：受损正文远离请求（>=1000 行）且不在所选列 ----------------
shutil.copy(W2DP, CORRUPT)
with wp.WaveformReader(CORRUPT) as r:
    # 选一个远离头尾的瓦片：行 2048..2079（瓦片行 64），列 4096..4351（瓦片列 16）
    k_bad = 64 * r._nct + 16
    loc = r._tile_location(k_bad)
    print(f"注入损坏的瓦片: 行 {loc.r0}:{loc.r0+loc.nr}，"
          f"列 {loc.c0}:{loc.c0+loc.nc}，文件字节 {loc.file_offset}")
# 翻转该瓦片负载中的一个字节（CRC 必然失败）
with open(CORRUPT, "r+b") as f:
    f.seek(loc.file_offset + 4 + 30)
    b = f.read(1)
    f.seek(loc.file_offset + 4 + 30)
    f.write(bytes([b[0] ^ 0xA5]))

# 请求 1：头部，行距离 2048 行，列 0/8191/8192/16383 均不在 4096..4351
t1 = run_case("损坏-头部查询", 0, 16, path=CORRUPT)
# 请求 2：尾部 16 行，行距离同样 >= 1000
t2 = run_case("损坏-尾部查询", 4080, 4096, path=CORRUPT)

# 直接命中受损瓦片必须报错，且报错指出行列范围与文件位置
with wp.WaveformReader(CORRUPT) as r:
    try:
        r.read_rows(loc.r0, loc.r0 + 5, [loc.c0 + 1])
    except wp.LocalDataError as e:
        msg = str(e)
        assert str(loc.r0) in msg and str(loc.c0) in msg and str(loc.file_offset) in msg
        print(f"[命中损坏] 明确报错并带行列/位置信息: {msg}")
    else:
        raise AssertionError("命中损坏瓦片未报错")
    # 同一读取对象：受损行范围内、未受损的列仍可读
    g = r.read_rows(loc.r0, loc.r0 + 5, [0])
    assert np.array_equal(g, arr[loc.r0:loc.r0 + 5][:, [0]])
    print("[同对象恢复] 局部错误后，未受影响范围读取正确")

os.remove(CORRUPT)
print("\n代表性数据验收全部通过 ✔")
