"""wavepack：可压缩、可随机访问的二维波形单文件格式。

典型用法
--------
写入::

    import numpy as np
    from wavepack import write_waveform, WaveformReader

    waveform = np.random.randn(4096, 16384).astype("int32")
    write_waveform("signals.w2dp", waveform)

按半开行区间与列号随机读取（列号可重复、可乱序）::

    with WaveformReader("signals.w2dp") as r:
        block = r.read_rows(100, 116, [0, 8191, 8192, 16383])
        # block == waveform[100:116][:, [0, 8191, 8192, 16383]]
        print(r.bytes_read)          # 累计真实读入字节
        print(r.last_query_bytes)    # 最近一次查询的读入字节

普通 joblib 接口不受影响，仍可通过 ``joblib_dump`` / ``joblib_load`` 使用。
"""

from .wavepack import (
    HeaderError,
    InvalidCoordinatesError,
    LocalDataError,
    TruncatedFileError,
    WaveformError,
    WaveformReader,
    joblib_dump,
    joblib_load,
    load_metadata,
    read_waveform,
    write_waveform,
)

__all__ = [
    "WaveformError",
    "HeaderError",
    "LocalDataError",
    "TruncatedFileError",
    "InvalidCoordinatesError",
    "WaveformReader",
    "write_waveform",
    "read_waveform",
    "load_metadata",
    "joblib_dump",
    "joblib_load",
]

__version__ = "1.0.0"
