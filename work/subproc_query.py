"""独立进程查询：只接收成品文件路径，不接触原始 npy。"""
import sys

sys.path.insert(0, "/home/node/.local/lib/python3.11/site-packages")
sys.path.insert(0, "/workspace/wavepack")
import numpy as np
import wavepack as wp

path = sys.argv[1]
start, stop = int(sys.argv[2]), int(sys.argv[3])
cols = [int(x) for x in sys.argv[4].split(",")]

with wp.WaveformReader(path) as r:
    print("metadata:", r.metadata)
    got = r.read_rows(start, stop, cols)
    total = r.bytes_read
print("shape:", got.shape, "dtype:", got.dtype)
print("cumulative_bytes_read:", total)
np.save(sys.argv[5], got)
