# wavepack —— 可压缩、可随机访问的二维波形单文件格式

巡检程序原先用 `joblib.load` 读取压缩的二维波形数组，任何小范围复核都要先
还原整个数组，文件越大越容易占满内存。`wavepack` 提供一种单文件容器格式
（魔数 `W2DP`），把数组切成定长相片（tile）独立压缩，并通过受哈希保护的
索引支持按“半开行区间 + 任意列号”直接定位，单次查询只触碰相关瓦片。

## 快速上手

```python
import numpy as np
from wavepack import write_waveform, WaveformReader

# 行 = 采样时刻，列 = 信号；任意非对象型数值 dtype
waveform = np.random.randn(4096, 16384).astype("int32")
write_waveform("signals.w2dp", waveform)

with WaveformReader("signals.w2dp") as r:
    # 半开行区间 [start, stop)，列号可乱序、可重复，输出严格保留请求顺序
    block = r.read_rows(100, 116, [0, 8191, 8192, 16383])
    # 等价于 waveform[100:116][:, [0, 8191, 8192, 16383]]
    assert block.dtype == waveform.dtype
    print(r.bytes_read)        # 该读取对象累计真实读入字节
    print(r.last_query_bytes)  # 最近一次查询读入的字节
```

也可以用一次性便捷函数：

```python
from wavepack import read_waveform, load_metadata
block = read_waveform("signals.w2dp", 100, 116, [0, 16383])
meta = load_metadata("signals.w2dp")  # 只校验文件头，不读正文
```

普通 joblib 持久化接口继续可用，互不影响：

```python
from wavepack import joblib_dump, joblib_load
joblib_dump(array, "legacy.joblib")
array2 = joblib_load("legacy.joblib")
```

## 文件布局

所有多字节整数均为小端：

```
+---------------------------------------------------------------+
| 文件头: b"W2DP" | u32 json_len | header_json | sha256(json)    |
+---------------------------------------------------------------+
| 瓦片记录 0..N-1：u32 payload_len | payload | u32 crc32(payload)|
|   payload = 迷你头(r0,c0,nr,nc,raw_len) + 压缩瓦片字节         |
+---------------------------------------------------------------+
| 索引区：定长 numpy 结构化记录（行列身份 + 压缩长度）           |
+---------------------------------------------------------------+
| 尾部：b"W2DP-IDX" | u64 index_len | sha256(index)             |
|       u64 index_offset | b"W2DP-END"                          |
+---------------------------------------------------------------+
```

- 正文瓦片的文件偏移由受哈希保护的索引前缀和推导，索引本身无需存偏移量。
- 打开时校验：文件头 SHA-256、索引 SHA-256、尾部魔数、索引长度与分块布局、
  正文区结束位置与索引偏移、每条索引的行列身份。公共结构损坏直接拒绝整个
  文件（`HeaderError`）。
- 每次读取瓦片时再逐项校验：
  1. 记录长度字段必须等于索引中的长度（防止查询被损坏长度导向别处）；
  2. 负载 CRC32 必须匹配（任何位翻转都不会返回未校验样本）；
  3. 迷你头中的 `(r0,c0,nr,nc)` 必须正好是该位置应有的瓦片身份——即使 CRC
     自洽，内容被换成另一处格式正确的样本也会报错，并指出期望/实际行列范围
     与文件字节位置；
  4. 压缩流必须严格单帧、无尾随字节、解压长度与形状/dtype 完全一致；
  5. 短读（文件截断）按实际字节数明确报 `TruncatedFileError`。

## 异常层级

```
WaveformError
├── HeaderError                 # 公共头/索引/尾部损坏：整文件不可信
├── LocalDataError              # 单个瓦片损坏
│   └── TruncatedFileError      # 记录被截断/短读
└── InvalidCoordinatesError     # 行区间或列号非法
```

- 非法坐标：行区间不在 `[0, nrows]`（半开）或列号不在 `[0, ncols)` 时抛出
  `InvalidCoordinatesError`；`start == stop` 返回形状 `(0, len(columns))` 的
  空数组，空列列表返回 `(nrows, 0)`，dtype 与原数组一致。
- 局部错误是隔离的：读取器不缓存瓦片，一次查询报错后，同一对象仍可读取未受
  影响的行列范围；同一进程随后也能打开另一份合法文件。

## 编码与依赖

- 默认 `codec="zstd"`（需要 `zstandard` 包，压缩率/速度均衡）；无该包时可用
  `codec="zlib"`，仅依赖标准库。
- 默认瓦片形状 32 行 × 256 列，可在写入时通过 `tile_rows` / `tile_cols`
  调整；读取端的粒度由文件头决定，无需调用方关心。

## 代表性数据实测

数据：4096 行 × 16384 列 `int32`（256 MiB），每列每 32 行共享一个独立值。

| 指标 | 实测 |
|---|---|
| 成品大小 | 8.48 MiB（原数组的 3.31%，要求 < 50%） |
| 打开 + 16 行 × 4 列查询累计读盘 | 135,607 字节 ≈ 0.13 MiB（上限 4 MiB） |
| 其中打开阶段 | 约 128 KiB（文件头 + 全量索引 + 尾部） |
| 单次查询读盘 | 约 4.2 KiB（4 个瓦片，含长度/CRC 等全部读入字节） |
| 头部 / 尾部 / 中部行区间 | 结果均与原数组同选择逐元素一致 |
| 远端瓦片损坏（相隔 ≥1000 行且不在所选列） | 查询仍正确，读盘量不变；命中损坏瓦片才报错 |

字节统计由只读文件包装器按真实 `read()` 调用计数，seek 不计、短读按实际
字节计，包含校验数据及读入后未使用的字节。

## 运行测试

```bash
python3 -I tests/test_wavepack.py   # 功能、边界、损坏隔离、joblib 互操作
python3 -I tests/test_attacks.py    # 伪造流、截断流、尾随字节、生命周期
python3 -I acceptance.py            # 256 MiB 代表性数据完整验收
```
