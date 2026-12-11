"""128 MiB 模板 × 8 个工作副本的内存与语义压力测试。

通过/失败判据：
1. 从“进程打开磁盘上的模板包”之前到 8 个副本全部完成读写且同时存活，
   RSS 峰值增量 <= 192 MiB（要求项）。
2. 同一副本内重叠视图的写入彼此立即可见（r0_a / r0_b / r0_rev）。
3. 8 个副本在同一逻辑位置写入不同值，各自保留、互不串扰。
4. 副本写入不影响模板文件与其他副本；未修改位置仍等于模板原值。
"""
import os
import resource
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, ".pydeps"))

import numpy as np
from tplpkg import TemplateReceiver, DuplicateVersionError

PACKAGE = "/workspace/data/template_v1.tpl"
STORE = "/workspace/data/receiver_store"
NAME = "calib"
VERSION = "1.0"
N_COPIES = 8
REGION_LEN = 16 * 1024
# 与构建脚本一致的四个区域起点（元素索引）
REGIONS = [1 * 1024 * 1024,
           9 * 1024 * 1024,
           17 * 1024 * 1024,
           25 * 1024 * 1024]
LIMIT_MIB = 192
# 区域之外、保证不会被测试写到的采样点
SAMPLE_POINTS = [100_000, 8_000_000, 16_000_000, 24_000_000, 30_000_000]


def rss_mib() -> float:
    # Linux: ru_maxrss 单位 KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def private_dirty_mib() -> float:
    """汇总进程 smaps 中所有匿名/私有脏页（COW 出来的实际代价）。"""
    total = 0
    with open("/proc/self/smaps", "r", encoding="ascii") as fh:
        for line in fh:
            if line.startswith(("Private_Dirty:", "Private_Clean:")):
                total += int(line.split()[1])  # KiB
    return total / 1024.0


def crc32_payload_of_package(path: str) -> int:
    import struct
    import zlib
    from tplpkg import _PREFIX, PAGE_SIZE, FOOTER_LEN
    with open(path, "rb") as fh:
        magic, hlen, n_elem, crc, itemsize, *_ = _PREFIX.unpack(
            fh.read(_PREFIX.size))
        payload_off = (hlen + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
        payload_size = n_elem * itemsize
        fh.seek(payload_off)
        calc = 0
        remaining = payload_size
        while remaining:
            chunk = fh.read(min(1 << 20, remaining))
            calc = zlib.crc32(chunk, calc)
            remaining -= len(chunk)
        footer = fh.read(FOOTER_LEN)
        assert footer[:8] == b"TPLEND01"
    return calc & 0xFFFFFFFF, crc


def main() -> int:
    failures = []

    # 接收端使用全新的存储目录，保证测量起点干净
    os.system(f"rm -rf {STORE}")
    recv = TemplateReceiver(STORE)

    rss_before = rss_mib()
    print(f"[measure] 打开包之前 RSS = {rss_before:.1f} MiB")
    t0 = time.perf_counter()
    info = recv.import_package(PACKAGE, expect_name=NAME,
                               expect_version=VERSION)
    t_import = time.perf_counter() - t0
    print(f"[import ] {info.name} {info.version}: "
          f"{info.element_count} 元素, {len(info.views)} 视图, "
          f"导入+校验耗时 {t_import:.2f}s, "
          f"当前 RSS = {rss_mib():.1f} MiB")

    # 重复导入必须被拒绝
    try:
        recv.import_package(PACKAGE, expect_name=NAME,
                            expect_version=VERSION)
        failures.append("重复导入未被拒绝")
    except DuplicateVersionError as exc:
        print(f"[dup    ] 已拒绝重复导入：{exc}")

    # 模板原值（在任何副本打开前，直接从磁盘包的负载读，作为对照）
    payload_crc, header_crc = crc32_payload_of_package(PACKAGE)
    assert payload_crc == header_crc
    original = {}
    with open(PACKAGE, "rb") as fh:
        for idx in SAMPLE_POINTS:
            fh.seek(info.payload_offset + idx * 4)
            original[idx] = np.frombuffer(fh.read(4), dtype="<i4")[0]
        base = REGIONS[0]
        fh.seek(info.payload_offset + (base + 8192) * 4)
        overlap_original = np.frombuffer(fh.read(4), dtype="<i4")[0]

    # 打开 8 个同时存活的工作副本
    copies = [recv.open_copy(NAME, VERSION) for _ in range(N_COPIES)]
    rss_after_open = rss_mib()
    print(f"[copies ] 8 个副本已打开，RSS = {rss_after_open:.1f} MiB "
          f"(+{rss_after_open - rss_before:.1f})")

    # 每个副本：四处区域各写自己的特征值；重叠区域通过两个视图分别写，
    # 并通过第三个负步长视图验证可见性。
    for ci, copy in enumerate(copies):
        marker = 1_000_000 + ci
        # 区域 0：r0_a 覆盖整段 [base, base+16384)
        copy.views["r0_a"][:] = marker
        # r0_b 与 r0_a 重叠（r0_b[k] == 逻辑元素 base+4096+k），
        # 覆盖其中 [base+4096, base+12288)，写另一个特征值
        copy.views["r0_b"][:] = -marker
        # r0_rev 是整段的负步长视图：r0_rev[16383] == 逻辑元素 base，
        # 经它写逻辑元素 base（该位置不在 r0_b 覆盖区内）
        copy.views["r0_rev"][-1] = 70_000 + ci
        # 其余三个相距 >=16 MiB 的区域
        for ri in (1, 2, 3):
            copy.views[f"r{ri}"][:] = marker + ri
        copy.views["strided"][::1024] = marker + 99

    rss_after_write = rss_mib()
    dirty = private_dirty_mib()
    print(f"[write  ] 全部读写完成，RSS = {rss_after_write:.1f} MiB "
          f"(峰值增量 {rss_after_write - rss_before:.1f})，"
          f"smaps 私有脏页 ≈ {dirty:.1f} MiB")

    # ---- 语义校验 -----------------------------------------------------
    for ci, copy in enumerate(copies):
        marker = 1_000_000 + ci
        base = REGIONS[0]

        # 1) 负步长视图写入对正步长视图立即可见（同一逻辑元素 base）
        if copy.views["r0_a"][0] != 70_000 + ci:
            failures.append(
                f"副本{ci}: r0_rev 写入未被 r0_a 看到 "
                f"({copy.views['r0_a'][0]} != {70_000 + ci})")
        # 反向：r0_a 的写入在负步长视图中同样立即可见
        if copy.views["r0_rev"][-2] != marker:
            failures.append(
                f"副本{ci}: r0_a 写入未被 r0_rev 看到 "
                f"({copy.views['r0_rev'][-2]} != {marker})")

        # 2) r0_b 写入对 r0_a 的重叠位置立即可见
        #    r0_b[k] 对应逻辑元素 base+4096+k；整个 r0_b 被写为 -marker
        for k in (0, 4095, 8191, 12287):
            got = copy.template[base + 4096 + k]
            if got != -marker:
                failures.append(
                    f"副本{ci}: r0_b 写入在 template 重叠位置不可见 "
                    f"k={k} got={got} want={-marker}")
        if copy.views["r0_b"][0] != copy.views["r0_a"][4096]:
            failures.append(f"副本{ci}: r0_a/r0_b 重叠位置值不一致")

        # 3) 非重叠位置与其他区域特征值正确
        if copy.views["r0_a"][2000] != marker:
            failures.append(
                f"副本{ci} 区域0 非重叠位置 got="
                f"{copy.views['r0_a'][2000]} want={marker}")
        for ri in (1, 2, 3):
            v = copy.views[f"r{ri}"]
            got = v[REGION_LEN // 2]
            want = marker + ri
            if got != want:
                failures.append(
                    f"副本{ci} 区域{ri}: got={got} want={want}")

        # 4) 未修改位置仍是模板原值
        for idx, want in original.items():
            if copy.template[idx] != want:
                failures.append(
                    f"副本{ci}: 未修改位置 {idx} 被改动 "
                    f"({copy.template[idx]} != {want})")

    # 5) 副本间隔离：同一逻辑位置（重叠区）保留 8 份不同的值
    seen = {c.views["r0_a"][0] for c in copies}
    if seen != {70_000 + i for i in range(N_COPIES)}:
        failures.append(f"副本间写入串扰：{sorted(seen)}")
    seen2 = {c.views["r0_b"][0] for c in copies}
    if seen2 != {-1_000_000 - i for i in range(N_COPIES)}:
        failures.append(f"副本间 r0_b 写入串扰：{sorted(seen2)}")

    # 6) 模板文件未被任何副本改动
    payload_crc_after, _ = crc32_payload_of_package(PACKAGE)
    if payload_crc_after != payload_crc:
        failures.append("模板包负载 CRC 在副本写入后发生变化")
    with open(PACKAGE, "rb") as fh:
        fh.seek(info.payload_offset + (REGIONS[0] + 8192) * 4)
        if np.frombuffer(fh.read(4), dtype="<i4")[0] != overlap_original:
            failures.append("模板文件重叠位置原值被改写")

    # 8 个副本此刻仍同时存活，取最终峰值判定
    rss_peak_delta = rss_mib() - rss_before
    print(f"[measure] 峰值 RSS 增量 = {rss_peak_delta:.1f} MiB "
          f"(预算 {LIMIT_MIB} MiB)，副本仍全部存活")

    # 关闭后再次打开同一版本，应得到干净的模板值
    for c in copies:
        c.close()
    fresh = recv.open_copy(NAME, VERSION)
    if fresh.template[REGIONS[0]] == 70_000:
        failures.append("关闭后重开的副本残留了旧写入")
    for idx, want in original.items():
        if fresh.template[idx] != want:
            failures.append("重开副本的未修改位置不等于模板原值")
    fresh.close()

    print()
    if failures:
        print("失败项：")
        for f in failures:
            print(" -", f)
        return 1
    if rss_peak_delta > LIMIT_MIB:
        print(f"内存超预算：{rss_peak_delta:.1f} > {LIMIT_MIB} MiB")
        return 1
    print("全部语义检查通过，且 RSS 峰值增量 "
          f"{rss_peak_delta:.1f} MiB <= {LIMIT_MIB} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
