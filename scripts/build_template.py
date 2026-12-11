"""构建 128 MiB 难压缩模板包（带命名视图，含负步长与重叠视图）。"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, ".pydeps"))

import numpy as np
from tplpkg import build_package

N_ELEM = 32 * 1024 * 1024          # 128 MiB / 4 字节
CHUNK = 1 << 20                    # 分块填充，避免额外大临时数组

# 四个相距 >=16 MiB 的 64 KiB 区域（64 KiB = 16384 个 int32）
REGIONS = [1 * 1024 * 1024,
           9 * 1024 * 1024,
           17 * 1024 * 1024,
           25 * 1024 * 1024]
REGION_LEN = 16 * 1024             # 元素数
OUT = "/workspace/data/template_v1.tpl"
NAME = "calib"
VERSION = "1.0"


def main() -> None:
    rng = np.random.default_rng(seed=20261211)
    template = np.empty(N_ELEM, dtype=np.dtype("<i4"))
    # 分块填充全范围随机 int32（高熵，难以压缩），避免额外大临时数组
    for start in range(0, N_ELEM, CHUNK):
        end = min(start + CHUNK, N_ELEM)
        template[start:end] = rng.integers(
            np.iinfo(np.int32).min, np.iinfo(np.int32).max,
            size=end - start, dtype=np.int32)

    base = REGIONS[0]
    views = {
        # 区域 0：两个重叠视图（同方向），共享同一逻辑元素
        "r0_a": template[base:base + REGION_LEN],
        "r0_b": template[base + 4096:base + 4096 + REGION_LEN],
        # 区域 0 的反向视图，负步长也覆盖同一区域
        "r0_rev": template[base + REGION_LEN - 1:base - 1:-1],
        "r1": template[REGIONS[1]:REGIONS[1] + REGION_LEN],
        "r2": template[REGIONS[2]:REGIONS[2] + REGION_LEN],
        "r3": template[REGIONS[3]:REGIONS[3] + REGION_LEN],
        # 一个带非单位步长的视图，用于验证步长处理
        "strided": template[2_000_000:4_000_000:3],
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build_package(OUT, NAME, VERSION, template, views)
    print(f"built {OUT}: {os.path.getsize(OUT) / (1 << 20):.1f} MiB, "
          f"{N_ELEM} elements, {len(views)} views")


if __name__ == "__main__":
    main()
