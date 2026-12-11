# tplpkg — 校准模板与命名视图的二进制打包/导入

## 解决的问题

`joblib.dump/load` 会把一组相互重叠的 NumPy 视图各自物化成独立数组，
重新加载后视图之间不再共享存储，改一个视图另一个看不到变化。本模块用自定义
容器格式 + `MAP_PRIVATE` 页级写时复制解决：

* 打包端：模板（一维 `int32`）+ 命名视图（元素单位的 offset/length/stride，
  支持正负步长）写入单个 `.tpl` 二进制包，带头部/尾部 CRC32。
* 接收端：按“模板名 + 版本”导入并登记，可对同一版本反复打开多个工作副本。
* 每个工作副本是同一份包文件的独立 `MAP_PRIVATE` mmap：
  - 同副本内所有视图建在同一块映射上，重叠位置的写入彼此**立即**可见；
  - 内核按 4 KiB 页做 COW，副本写入不影响模板文件，也不影响其他副本；
  - 未触碰的页与文件页缓存共享，不占匿名内存，8 个副本写 ~2 MiB 时
    进程 RSS 增量只有数 MiB 量级（预算 192 MiB）。

## 接口

```python
import numpy as np
from tplpkg import build_package, TemplateReceiver

# ---- 打包端 ----
template = np.arange(1024, dtype=np.int32)
views = {
    "head":   template[:128],            # 直接传 NumPy 视图
    "tail":   template[-64::2],
    "back":   template[1023::-1][:32],   # 负步长
    "manual": (512, 64, -1),             # 或 (offset, length, stride)
}
build_package("calib-1.0.tpl", "calib", "1.0", template, views)

# ---- 接收端 ----
recv = TemplateReceiver("./receiver_store")          # 持久化目录
recv.import_package("calib-1.0.tpl",
                    expect_name="calib", expect_version="1.0")

copy = recv.open_copy("calib", "1.0")
copy.template                 # 可写 ndarray：整个模板
copy.views["back"]            # 可写命名视图（支持负步长）
copy.views["head"][0] = 9     # 经视图写入…
assert copy.template[0] == 9  # …同副本内立即可见
copy.close()                  # 或 with recv.open_copy(...) as copy
```

## 异常与坏包语义

| 异常 | 触发场景 |
| --- | --- |
| `BadPackageError` | 截断、魔数/编码错误、视图越界、CRC 不匹配；消息点名受影响的模板或视图 |
| `InvalidPackageError` | 包本身合法但模板名/版本/dtype 与调用者要求不符 |
| `DuplicateVersionError` | 同名同版本的**合法**包已确认导入；已确认版本原样保留 |
| `UnknownTemplateError` | 打开未导入（含坏包尝试失败）的模板/版本 |

* 导入在校验全部通过后才原子落盘并更新清单，坏包不留下任何部分状态，
  随后可继续导入合法包；坏版本不可打开，已打开的副本不受影响。
* 坏版本尝试失败不占用版本号，补送同版本合法包可正常导入。
* 新版本导入后，旧版本已打开的副本继续使用原数据与共享关系。

## 包格式（小端）

```
头部（页对齐，4096 倍数）
  固定前缀: magic "TPLPKG01" | header_len | element_count |
            payload_crc32 | itemsize=4 | dtype='i' |
            name_len | version_len | view_count
  模板名(UTF-8) | 版本(UTF-8)
  每个视图: name_len | offset(Q) | length(Q) | stride(q, 可负) | 名称(UTF-8)
  零填充至页边界
负载: element_count * 4 字节原始 int32
尾部: "TPLEND01" | payload_crc32 | payload_size  (共 20 字节)
```

## 脚本

* `scripts/build_template.py` — 生成 128 MiB 高熵（难压缩）模板包。
* `scripts/stress_test.py` — 8 副本 × 4 区域（含重叠/负步长视图）语义与
  RSS 峰值增量 ≤ 192 MiB 验收。
* `scripts/error_tests.py` — 坏包隔离、版本并存、恢复导入等 12 组用例。

运行（本机 numpy 以 wheel 解压方式放在 `/workspace/.pydeps`）：

```bash
PYTHONPATH=/workspace/.pydeps python3 -I scripts/build_template.py
PYTHONPATH=/workspace/.pydeps python3 -I scripts/stress_test.py
PYTHONPATH=/workspace/.pydeps python3 -I scripts/error_tests.py
```

注：`-I` 隔离模式下脚本会自行把项目根与依赖目录加入 `sys.path`。
