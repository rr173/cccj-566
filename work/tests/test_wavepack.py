"""wavepack 功能与损坏处理测试。"""
import os
import shutil
import struct
import sys
import zlib

# -I 隔离模式下显式加入受控依赖路径（不依赖 cwd/环境变量自动加载）
sys.path.insert(0, "/home/node/.local/lib/python3.11/site-packages")
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/wavepack")

import numpy as np  # noqa: E402
import wavepack as wp  # noqa: E402

DATA = "/workspace/work/data"
os.makedirs(DATA, exist_ok=True)


def fresh(name):
    p = os.path.join(DATA, name)
    if os.path.exists(p):
        os.remove(p)
    return p


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def test_roundtrip_dtypes():
    print("== 各 dtype 往返 ==")
    rng = np.random.default_rng(1)
    dtypes = [
        "int8", "uint8", "int16", "uint16", "int32", "uint32",
        "int64", "uint64", "float32", "float64", "complex64", "complex128",
    ]
    for dt in dtypes:
        arr = rng.normal(size=(70, 100)).astype(dt)
        if np.issubdtype(np.dtype(dt).type, np.integer):
            info = np.iinfo(dt)
            arr = rng.integers(max(info.min, -1000), min(info.max, 1000),
                               size=(70, 100), dtype=dt)
        p = fresh(f"rt_{dt}.w2dp")
        wp.write_waveform(p, arr, tile_rows=16, tile_cols=32)
        with wp.WaveformReader(p) as r:
            check(r.shape == arr.shape, f"{dt} shape")
            check(r.dtype == arr.dtype, f"{dt} dtype 保留")
            got = r.read_rows(0, 70, list(range(100)))
            check(np.array_equal(got, arr), f"{dt} 全量一致")
            sel = r.read_rows(10, 26, [3, 0, 99, 3, 50])
            check(np.array_equal(sel, arr[10:26][:, [3, 0, 99, 3, 50]]),
                  f"{dt} 列顺序与重复保留")
        os.remove(p)


def test_empty_and_bounds():
    print("== 空区间与非法坐标 ==")
    arr = np.arange(20 * 12, dtype=np.int32).reshape(20, 12)
    p = fresh("bounds.w2dp")
    wp.write_waveform(p, arr, tile_rows=8, tile_cols=5)
    with wp.WaveformReader(p) as r:
        empty = r.read_rows(5, 5, [1, 2])
        check(empty.shape == (0, 2) and empty.dtype == arr.dtype,
              "空行区间返回 (0, ncols) 空数组")
        empty2 = r.read_rows(0, 4, [])
        check(empty2.shape == (4, 0), "空列列表返回 (nrows, 0)")
        both = r.read_rows(7, 7, [])
        check(both.shape == (0, 0), "双空返回 (0,0)")
        for args in [(-1, 5, [0]), (5, 21, [0]), (5, 3, [0]),
                     (0, 20, [12]), (0, 20, [-1])]:
            try:
                r.read_rows(*args)
            except wp.InvalidCoordinatesError:
                pass
            else:
                raise AssertionError(f"应报错: {args}")
        check(True, "越界行/列均明确报错")
    os.remove(p)


def test_arbitrary_selection():
    print("== 任意行列选择（跨瓦片）==")
    rng = np.random.default_rng(2)
    arr = rng.integers(-10**6, 10**6, size=(100, 80), dtype=np.int64)
    p = fresh("sel.w2dp")
    wp.write_waveform(p, arr, tile_rows=32, tile_cols=16)
    with wp.WaveformReader(p) as r:
        for (a, b, cols) in [
            (0, 1, [79]),
            (31, 33, [0, 15, 16, 79]),
            (64, 100, [79, 0, 40, 40, 1]),
            (0, 100, list(range(80))[::-1]),
        ]:
            got = r.read_rows(a, b, cols)
            check(np.array_equal(got, arr[a:b][:, cols]),
                  f"行{a}:{b} 列{cols[:4]}... 一致")
    os.remove(p)


def test_big_endian_and_float():
    print("== 大端 dtype 与非连续输入 ==")
    rng = np.random.default_rng(3)
    arr = rng.integers(0, 1000, size=(40, 30), dtype="i4").astype(">i4")
    p = fresh("be.w2dp")
    wp.write_waveform(p, arr, tile_rows=10, tile_cols=10)
    with wp.WaveformReader(p) as r:
        got = r.read_rows(5, 25, [29, 0, 29])
        check(got.dtype == np.dtype("<i4"), "读回统一为本机字节序")
        check(np.array_equal(got, arr[5:25][:, [29, 0, 29]].astype("<i4")),
              "大端数据数值一致")
    os.remove(p)

    base = rng.normal(size=(60, 60)).astype(np.float32)
    arr = base[::2, ::3]  # 非连续
    check(not arr.flags["C_CONTIGUOUS"], "构造确为非连续数组")
    p = fresh("noncontig.w2dp")
    wp.write_waveform(p, arr)
    with wp.WaveformReader(p) as r:
        got = r.read_rows(0, arr.shape[0], list(range(arr.shape[1])))
        check(np.array_equal(got, np.ascontiguousarray(arr)), "非连续输入正确")
    os.remove(p)


def test_rejected_inputs():
    print("== 非法写入输入 ==")
    for bad in [
        np.array([1, 2, 3]),
        np.ones((3, 3), dtype=object),
        np.zeros((0, 5), dtype=np.int32),
    ]:
        try:
            wp.write_waveform(fresh("bad.w2dp"), bad)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"应拒绝 {bad!r}")
    check(True, "一维/对象型/空数组被拒绝")


def test_corruption_isolation():
    print("== 局部损坏：CRC、截断、身份交换 ==")
    rng = np.random.default_rng(4)
    arr = rng.integers(-1000, 1000, size=(200, 64), dtype=np.int32)
    p = fresh("corrupt.w2dp")
    wp.write_waveform(p, arr, tile_rows=32, tile_cols=16)

    # 找到一个远离头部查询区域的瓦片（行 128..159）的文件位置
    with wp.WaveformReader(p) as r:
        loc_bad = r._tile_location(4 * r._nct + 1)  # 行128, 列16..31
        loc_ok = r._tile_location(0)
    bad_off = loc_bad.file_offset

    def mutate(offset, data):
        with open(p, "r+b") as f:
            f.seek(offset)
            f.write(data)

    # --- 1) 翻转负载中的一个字节：CRC 必须拦截 -----------------------------
    shutil.copy(p, p + ".orig")
    mutate(bad_off + 4 + 20, b"\xff")
    with wp.WaveformReader(p) as r:
        try:
            r.read_rows(128, 140, [20])
        except wp.LocalDataError as e:
            check("CRC32" in str(e), f"翻转字节触发 CRC 报错: {e}")
        else:
            raise AssertionError("损坏瓦片未被发现")
        # 同一读取对象，未受影响范围仍可正确读取
        got = r.read_rows(0, 16, [0, 63])
        check(np.array_equal(got, arr[0:16][:, [0, 63]]),
              "同一读取对象在局部错误后仍能读取未受影响范围")
        got2 = r.read_rows(128, 140, [0])  # 不同列瓦片，未损坏
        check(np.array_equal(got2, arr[128:140][:, [0]]),
              "受损行范围中未受损的列仍可读")
    shutil.copy(p + ".orig", p)

    # --- 2) 截断 ------------------------------------------------------------
    # 2a) 打开后底层文件被截断：记录级短读 -> TruncatedFileError
    with wp.WaveformReader(p) as r:
        with open(p, "r+b") as f:
            f.truncate(bad_off + 6)
        try:
            r.read_rows(128, 140, [20])
        except wp.TruncatedFileError as e:
            check("截断" in str(e), f"截断记录明确报错: {e}")
        else:
            raise AssertionError("截断未被发现")
        got = r.read_rows(0, 10, [1])
        check(np.array_equal(got, arr[0:10][:, [1]]),
              "截断后同一读取对象的其它范围仍可读")
    # 2b) 重新打开已截断文件：结构校验阶段明确拒绝
    try:
        wp.WaveformReader(p)
    except (wp.HeaderError, wp.TruncatedFileError) as e:
        check(True, f"重新打开截断文件被拒绝: {e}")
    else:
        raise AssertionError("截断文件应在打开时被拒绝")
    shutil.copy(p + ".orig", p)

    # --- 3) 身份交换：两个等长瓦片的负载整体互换，CRC 各自仍正确 -----------
    with wp.WaveformReader(p) as r:
        seen: dict[int, int] = {}
        ka = kb = None
        for k in range(r._index.shape[0]):
            pl = int(r._index[k]["compressed_length"])
            if pl in seen:
                ka, kb = seen[pl], k
                break
            seen[pl] = k
        check(ka is not None, "找到一对等长瓦片")
        loc_a = r._tile_location(ka)
        loc_b = r._tile_location(kb)
    check(loc_a.payload_length == loc_b.payload_length, "两瓦片等长以便交换")
    rec_len = 4 + loc_a.payload_length + 4  # 长度前缀 + 负载 + CRC
    with open(p, "r+b") as f:
        f.seek(loc_a.file_offset)
        ra = f.read(rec_len)
        f.seek(loc_b.file_offset)
        rb = f.read(rec_len)
        f.seek(loc_a.file_offset)
        f.write(rb)
        f.seek(loc_b.file_offset)
        f.write(ra)
    with wp.WaveformReader(p) as r:
        try:
            r.read_rows(loc_a.r0, loc_a.r0 + loc_a.nr, [loc_a.c0])
        except wp.LocalDataError as e:
            msg = str(e)
            check("身份" in msg and "行" in msg and "列" in msg,
                  f"身份交换被拦截并指出行列范围: {msg}")
        else:
            raise AssertionError("身份交换未被发现")
        # 交换区之外仍正常：选一个未参与交换的瓦片
        k_free = next(k for k in range(r._index.shape[0])
                      if k not in (ka, kb))
        lf = r._tile_location(k_free)
        got = r.read_rows(lf.r0, lf.r0 + lf.nr, [lf.c0])
        check(np.array_equal(
            got, arr[lf.r0:lf.r0 + lf.nr][:, [lf.c0]]),
            "交换区之外读取正确")
    shutil.copy(p + ".orig", p)

    # --- 4) 长度字段篡改：查询被导向别处也必须报错 -------------------------
    mutate(loc_ok.file_offset, struct.pack("<I", loc_ok.payload_length + 7))
    with wp.WaveformReader(p) as r:
        try:
            r.read_rows(0, 10, [0])
        except wp.LocalDataError as e:
            check("记录长度损坏" in str(e), f"长度篡改被拦截: {e}")
        else:
            raise AssertionError("长度篡改未被发现")
    shutil.copy(p + ".orig", p)

    # --- 5) raw_len 篡改（CRC 会先发现；再构造 CRC 正确但 raw_len 错误）----
    with open(p, "r+b") as f:
        off = loc_ok.file_offset + 4 + 12  # 迷你头中 raw_len 字段
        f.seek(off)
        f.write(struct.pack("<I", 99999))
        f.seek(loc_ok.file_offset + 4)
        payload = f.read(loc_ok.payload_length)
        new_crc = zlib.crc32(payload) & 0xFFFFFFFF
        f.seek(loc_ok.file_offset + 4 + loc_ok.payload_length)
        f.write(struct.pack("<I", new_crc))
    with wp.WaveformReader(p) as r:
        try:
            r.read_rows(0, 10, [0])
        except wp.LocalDataError as e:
            check("原始长度" in str(e) or "解码失败" in str(e),
                  f"伪造 CRC 但 raw_len 错误仍被拦截: {e}")
        else:
            raise AssertionError("raw_len 篡改未被发现")
    shutil.copy(p + ".orig", p)

    os.remove(p)
    os.remove(p + ".orig")


def test_header_corruption():
    print("== 公共头/索引/尾部损坏：整文件拒绝 ==")
    arr = np.arange(50 * 20, dtype=np.int32).reshape(50, 20)
    p = fresh("hdr.w2dp")
    wp.write_waveform(p, arr)
    size = os.path.getsize(p)
    clean = p + ".clean"
    shutil.copy(p, clean)

    def expect_header(desc):
        try:
            wp.WaveformReader(p)
        except wp.HeaderError as e:
            print("  ok:", desc, "->", e)
        else:
            raise AssertionError(desc)
        shutil.copy(clean, p)  # 每个子用例后还原干净文件

    # 魔数
    with open(p, "r+b") as f:
        f.seek(0)
        f.write(b"XXXX")
    expect_header("魔数损坏")

    # 头部 JSON 翻转一字节 -> 摘要失败
    with open(p, "r+b") as f:
        f.seek(8)
        b = f.read(1)
        f.seek(8)
        f.write(bytes([b[0] ^ 0xFF]))
    expect_header("头摘要不匹配")

    # 索引区翻转一字节 -> 索引摘要失败
    with open(p, "r+b") as f:
        f.seek(size - 64)
        magic, ilen, digest, ioff, end = wp._TRAILER.unpack(f.read(64))
        f.seek(ioff + 5)
        b = f.read(1)
        f.seek(ioff + 5)
        f.write(bytes([b[0] ^ 0x01]))
    expect_header("索引摘要不匹配")

    # 尾部魔数
    with open(p, "r+b") as f:
        f.seek(size - 8)
        f.write(b"XXXXXXXX")
    expect_header("尾部魔数损坏")

    # 完全截断
    with open(p, "r+b") as f:
        f.truncate(40)
    expect_header("文件被整体截断")

    # 非本格式文件
    with open(p, "wb") as f:
        f.write(b"not a wavepack file at all" * 10)
    expect_header("外来文件被拒绝")
    os.remove(p)
    os.remove(clean)


def test_zlib_codec():
    print("== zlib 回退编解码 ==")
    rng = np.random.default_rng(5)
    arr = rng.normal(size=(96, 48)).astype(np.float64)
    p = fresh("zlib.w2dp")
    wp.write_waveform(p, arr, codec="zlib", tile_rows=16, tile_cols=16)
    with wp.WaveformReader(p) as r:
        check(r.metadata["codec"] == "zlib", "codec 元数据为 zlib")
        got = r.read_rows(10, 90, [47, 0, 20])
        check(np.array_equal(got, arr[10:90][:, [47, 0, 20]]), "zlib 数据一致")
    os.remove(p)


def test_joblib_interop():
    print("== 普通 joblib 接口仍可用 ==")
    import joblib
    arr = np.random.default_rng(6).integers(0, 100, size=(50, 50), dtype=np.int16)
    p = fresh("plain.joblib")
    wp.joblib_dump(arr, p)
    back = wp.joblib_load(p)
    check(np.array_equal(back, arr), "joblib_dump/load 往返一致")
    # 直接使用 joblib 自身接口
    p2 = fresh("plain2.joblib")
    joblib.dump({"a": arr, "b": [1, 2, 3]}, p2, compress=("zlib", 3))
    obj = joblib.load(p2)
    check(np.array_equal(obj["a"], arr) and obj["b"] == [1, 2, 3],
          "原生 joblib.dump/load 不受影响")
    os.remove(p)
    os.remove(p2)


def test_reader_reuse_across_files():
    print("== 进程内连续打开多份文件 ==")
    rng = np.random.default_rng(7)
    paths = []
    for i in range(3):
        a = rng.integers(0, i + 10, size=(64, 32), dtype=np.int32)
        p = fresh(f"multi{i}.w2dp")
        wp.write_waveform(p, a, tile_rows=8, tile_cols=8)
        paths.append((p, a))
    readers = [wp.WaveformReader(p) for p, _ in paths]
    for (p, a), r in zip(paths, readers):
        got = r.read_rows(0, 64, list(range(32)))
        check(np.array_equal(got, a), f"{os.path.basename(p)} 独立读取正确")
        r.close()
    # 损坏文件之后再打开合法文件
    bad = fresh("badfile.w2dp")
    good = fresh("goodfile.w2dp")
    wp.write_waveform(bad, paths[0][1])
    wp.write_waveform(good, paths[1][1])
    with open(bad, "r+b") as f:
        f.seek(2)
        f.write(b"??")
    try:
        wp.WaveformReader(bad)
    except wp.HeaderError:
        pass
    with wp.WaveformReader(good) as r:
        check(np.array_equal(r.read_rows(0, 10, [1]), paths[1][1][0:10][:, [1]]),
              "拒绝损坏文件后，合法文件仍可正常打开")
    os.remove(bad)
    os.remove(good)
    for p, _ in paths:
        os.remove(p)


if __name__ == "__main__":
    test_roundtrip_dtypes()
    test_empty_and_bounds()
    test_arbitrary_selection()
    test_big_endian_and_float()
    test_rejected_inputs()
    test_corruption_isolation()
    test_header_corruption()
    test_zlib_codec()
    test_joblib_interop()
    test_reader_reuse_across_files()
    print("\n全部测试通过 ✔")
