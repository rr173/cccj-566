"""生成代表性波形：256 MiB int32，4096 行 x 16384 列，每列每 32 行一个独立值。"""
import os
import sys

sys.path.insert(0, "/home/node/.local/lib/python3.11/site-packages")
import numpy as np

OUT = sys.argv[1]
rng = np.random.default_rng(20261211)
nrows, ncols = 4096, 16384
assert nrows % 32 == 0
seg = rng.integers(
    np.iinfo(np.int32).min, np.iinfo(np.int32).max,
    size=(nrows // 32, ncols), dtype=np.int32,
)
arr = np.repeat(seg, 32, axis=0)
assert arr.shape == (4096, 16384) and arr.dtype == np.int32
tmp = OUT + ".npy"
np.save(tmp, arr)
os.replace(tmp, OUT)
print("saved", OUT, arr.shape, arr.dtype, f"{arr.nbytes/2**20:.1f} MiB")
