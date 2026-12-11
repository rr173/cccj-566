"""wavepack 命令行：查看元数据或执行一次查询并导出 .npy。

示例
----
查看元数据:
    python -m wavepack info signals.w2dp

查询行 [100,116)、列 0,8191,8192,16383 并导出:
    python -m wavepack query signals.w2dp 100 116 0,8191,8192,16383 -o block.npy
"""
import argparse
import sys

import numpy as np

from .wavepack import WaveformReader, load_metadata


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="wavepack")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="查看文件元数据")
    p_info.add_argument("path")

    p_query = sub.add_parser("query", help="按行区间和列号查询并导出 .npy")
    p_query.add_argument("path")
    p_query.add_argument("start", type=int)
    p_query.add_argument("stop", type=int)
    p_query.add_argument(
        "columns", help="逗号分隔的列号，可重复，例如 0,8191,16383,0"
    )
    p_query.add_argument("-o", "--output", help="输出 .npy 路径（缺省打印摘要）")

    args = parser.parse_args(argv)

    if args.cmd == "info":
        meta = load_metadata(args.path)
        for key in sorted(meta):
            print(f"{key}: {meta[key]}")
        return 0

    cols = [int(x) for x in args.columns.split(",") if x != ""]
    with WaveformReader(args.path) as reader:
        block = reader.read_rows(args.start, args.stop, cols)
        print(
            f"shape={block.shape} dtype={block.dtype} "
            f"bytes_read={reader.bytes_read} "
            f"last_query_bytes={reader.last_query_bytes}",
            file=sys.stderr,
        )
    if args.output:
        np.save(args.output, block)
        print(f"已写入 {args.output}", file=sys.stderr)
    else:
        np.set_printoptions(threshold=20, edgeitems=2)
        print(block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
