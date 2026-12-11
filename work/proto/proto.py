import numpy as np, zstandard as zstd, time, os
rng = np.random.default_rng(0)
nrows, ncols = 4096, 16384
seg = rng.integers(np.iinfo(np.int32).min, np.iinfo(np.int32).max,
                   size=(nrows//32, ncols), dtype=np.int32)
arr = np.repeat(seg, 32, axis=0)
print("array", arr.shape, arr.dtype, arr.nbytes/2**20, "MiB")
R, C = 32, 256
cctx = zstd.ZstdCompressor(level=3)
sizes = []
t0 = time.time()
for tr in range(nrows//R):
    r0, r1 = tr*R, (tr+1)*R
    for tc in range(ncols//C):
        c0, c1 = tc*C, (tc+1)*C
        blk = np.ascontiguousarray(arr[r0:r1, c0:c1])
        comp = cctx.compress(blk.view(np.uint8).data.cast('B'))
        sizes.append(len(comp))
tot = sum(sizes) + 8192*12
print("tiles", len(sizes), "compressed body MiB", sum(sizes)/2**20,
      "with index", tot/2**20, "ratio", arr.nbytes/tot)
print("per-tile bytes: max", max(sizes), "mean", tot//len(sizes))
print("elapsed", round(time.time()-t0,1), "s")
