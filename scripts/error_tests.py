"""坏包隔离、版本并存与恢复导入的端到端测试。

覆盖需求：
* 截断 / 无法解码 / 越界视图 -> 报错并点名受影响的模板或视图；
* 坏包之后同一接收端仍能导入合法包；坏版本不可打开；
* 已打开副本在后续导入（含坏包导入尝试）期间持续可读写；
* 同名新版本导入后，旧副本保持原值与共享关系，新版本可独立开副本；
* 坏版本尝试后补送合法包可正常导入；
* 同版本合法包已存在时拒绝重复导入并保留已确认版本。
"""
import os
import shutil
import struct
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, ".pydeps"))

import numpy as np
from tplpkg import (
    TemplateReceiver, build_package, inspect_package,
    BadPackageError, InvalidPackageError, DuplicateVersionError,
    UnknownTemplateError, _PREFIX, _FOOTER, PAGE_SIZE, FOOTER_LEN,
)

failures = []


def check(cond, msg):
    print(("  ok  " if cond else " FAIL ") + msg)
    if not cond:
        failures.append(msg)


def make_pkg(path, name, version, n=4096, views=None, seed=1):
    rng = np.random.default_rng(seed)
    t = rng.integers(-10 ** 6, 10 ** 6, size=n, dtype=np.int32)
    views = views or {"head": t[:64], "tail": t[-128::2],
                      "back": t[n - 1::-1][:32]}
    build_package(path, name, version, t, views)
    return t


def main():
    work = tempfile.mkdtemp(prefix="tplpkg_err_")
    store = os.path.join(work, "store")
    recv = TemplateReceiver(store)
    good = os.path.join(work, "good.tpl")
    t1 = make_pkg(good, "alpha", "1", n=4096, seed=11)

    print("== 1. 合法包基线导入 ==")
    info = recv.import_package(good)
    check(info.name == "alpha" and info.version == "1", "alpha 1 导入成功")
    copy_a = recv.open_copy("alpha", "1")
    check(np.array_equal(copy_a.template, t1), "副本初始值等于模板")
    check(copy_a.views["back"][0] == t1[-1], "负步长视图首元素正确")

    print("== 2. 重复导入同版本被拒绝，已确认版本不变 ==")
    try:
        recv.import_package(good)
        check(False, "重复导入应抛 DuplicateVersionError")
    except DuplicateVersionError:
        check(True, "重复导入抛出 DuplicateVersionError")
    check(len(recv.list_templates()["alpha"]) == 1, "版本清单仍只有一个")

    print("== 3. 截断包（尾部缺失）报错并点名模板 ==")
    trunc = os.path.join(work, "trunc.tpl")
    shutil.copyfile(good, trunc)
    os.truncate(trunc, os.path.getsize(trunc) - FOOTER_LEN - 100)
    try:
        recv.import_package(trunc)
        check(False, "截断包应被拒绝")
    except BadPackageError as exc:
        check("alpha" in str(exc), f"错误点名模板 alpha: {exc}")

    print("== 4. 头部魔数损坏（无法解码）报错 ==")
    badmagic = os.path.join(work, "badmagic.tpl")
    shutil.copyfile(good, badmagic)
    with open(badmagic, "r+b") as fh:
        fh.write(b"XXXXXXXX")
    try:
        recv.import_package(badmagic)
        check(False, "魔数损坏包应被拒绝")
    except BadPackageError as exc:
        check("魔数" in str(exc) or "解码" in str(exc), f"提示无法解码: {exc}")

    print("== 5. 越界视图报错并点名视图与模板 ==")
    oob = os.path.join(work, "oob.tpl")
    t_bad = np.arange(1024, dtype=np.int32)
    try:
        build_package(oob, "beta", "9", t_bad,
                      {"inside": (0, 8, 1), "evil": (1000, 100, 1)})
        check(False, "越界视图应在打包时被拒绝")
    except BadPackageError as exc:
        check("evil" in str(exc) and "beta" in str(exc),
              f"打包阶段点名视图 evil/模板 beta: {exc}")
    check(not os.path.exists(oob), "打包失败后无残留文件")

    # 手工构造一个头部声明越界视图、其余结构完整的包，验证导入端检查
    oob2 = os.path.join(work, "oob2.tpl")
    build_package(oob2, "beta", "9", t_bad,
                  {"inside": (0, 8, 1), "fine": (10, 4, -1)})
    with open(oob2, "r+b") as fh:
        raw = fh.read()
    # 找到 fine 视图条目并把它的 offset 改成越界值
    ent = struct.pack("<HQQq", 4, 10, 4, -1)
    evil_ent = struct.pack("<HQQq", 4, 2000, 4, -1)
    pos = raw.find(ent)
    check(pos > 0, "定位到 fine 视图条目")
    raw = raw[:pos] + evil_ent + raw[pos + len(ent):]
    with open(oob2, "wb") as fh:
        fh.write(raw)
    try:
        recv.import_package(oob2)
        check(False, "导入端应拒绝越界视图")
    except BadPackageError as exc:
        check("fine" in str(exc) and "beta" in str(exc),
              f"导入端点名视图 fine/模板 beta: {exc}")

    print("== 6. 负载 CRC 损坏（payload 翻转一字节）报错 ==")
    corrupt = os.path.join(work, "corrupt.tpl")
    shutil.copyfile(good, corrupt)
    with open(corrupt, "r+b") as fh:
        fh.seek(PAGE_SIZE + 1234)
        b = fh.read(1)
        fh.seek(PAGE_SIZE + 1234)
        fh.write(bytes([b[0] ^ 0xFF]))
    try:
        recv.import_package(corrupt)
        check(False, "损坏负载应被 CRC 拒绝")
    except BadPackageError as exc:
        check("alpha" in str(exc) and "CRC" in str(exc),
              f"CRC 错误点名 alpha: {exc}")
    except DuplicateVersionError:
        check(False, "损坏包即使版本已存在也必须按坏包报错，不能报重复")
    # 已确认的 alpha 1 仍然完好可开
    still = recv.open_copy("alpha", "1")
    check(np.array_equal(still.template, t1), "坏包尝试后已确认版本完好")
    still.close()

    print("== 7. 坏包之后合法包仍可导入；坏版本不可打开 ==")
    # 再送一次已存在的合法包会被拒，但接收端状态完好、可继续导入新包
    try:
        recv.import_package(good)
        check(False, "重复导入应被拒绝")
    except DuplicateVersionError:
        check(True, "重复导入仍被拒绝，接收端状态完好")
    good2 = os.path.join(work, "good2.tpl")
    t2 = make_pkg(good2, "gamma", "3", n=2048, seed=22)
    recv.import_package(good2)
    check("gamma" in recv.list_templates(), "坏包后合法包 gamma 导入成功")
    for bad_name, bad_ver in [("beta", "9"), ("alpha", "77")]:
        try:
            recv.open_copy(bad_name, bad_ver)
            check(False, f"{bad_name} {bad_ver} 不应可打开")
        except UnknownTemplateError:
            check(True, f"坏/未知版本 {bad_name} {bad_ver} 不可打开")

    print("== 8. 坏版本尝试后补送同版本合法包 ==")
    # beta 9 此前只有坏包尝试，未登记；现在送合法包
    good_beta = os.path.join(work, "good_beta.tpl")
    t_beta = make_pkg(good_beta, "beta", "9", n=1024, seed=33)
    recv.import_package(good_beta)
    bc = recv.open_copy("beta", "9")
    check(np.array_equal(bc.template, t_beta), "补送的 beta 9 可正常打开")
    bc.close()

    print("== 9. 新版本并存：旧副本持续可用，共享关系保持 ==")
    # copy_a 从第 1 步一直存活；向其重叠视图写入并验证
    copy_a.views["head"][:16] = 424242
    check(np.all(copy_a.template[:16] == 424242),
          "旧副本视图写入对 template 立即可见")
    good_v2 = os.path.join(work, "good_v2.tpl")
    t1_v2 = make_pkg(good_v2, "alpha", "2", n=4096, seed=44)
    recv.import_package(good_v2)
    check(recv.list_templates()["alpha"] == ["1", "2"], "两个版本并存")
    # 导入新版本后旧副本仍是自己的值与共享关系
    check(np.all(copy_a.template[:16] == 424242),
          "导入新版本后旧副本修改保留")
    check(copy_a.views["head"][0] == 424242, "旧副本视图共享关系保持")
    c2 = recv.open_copy("alpha", "2")
    check(np.array_equal(c2.template, t1_v2), "新版本副本值为新版本数据")
    c2.views["head"][0] = -7
    check(c2.template[0] == -7 and copy_a.template[0] == 424242,
          "新旧版本副本互相隔离")
    c2.close()

    print("== 10. 名称/版本不匹配 ==")
    try:
        recv.import_package(good, expect_name="alpha", expect_version="9")
        check(False, "版本不匹配应拒绝")
    except InvalidPackageError:
        check(True, "版本不匹配抛 InvalidPackageError")
    try:
        inspect_package(good, expect_name="other")
        check(False, "名称不匹配应拒绝")
    except InvalidPackageError:
        check(True, "名称不匹配抛 InvalidPackageError")

    print("== 11. 空模板/零长视图边界 ==")
    edge = os.path.join(work, "edge.tpl")
    t0 = np.zeros(0, dtype=np.int32)
    build_package(edge, "empty", "1", t0, {"nothing": (0, 0, 1)})
    recv.import_package(edge)
    ec = recv.open_copy("empty", "1")
    check(ec.template.shape == (0,) and ec.views["nothing"].shape == (0,),
          "零长模板与零长视图可打开")
    ec.views["nothing"][:]  # 不报错即可
    ec.close()

    print("== 12. 接收端重建（新进程模拟）后清单仍在 ==")
    recv2 = TemplateReceiver(store)
    check(recv2.list_templates() == recv.list_templates(),
          "重建接收端后版本清单一致")
    reborn = recv2.open_copy("alpha", "1")
    check(np.array_equal(reborn.template, t1), "持久化后重开值正确")
    reborn.close()

    copy_a.close()
    shutil.rmtree(work)
    print()
    if failures:
        print(f"{len(failures)} 项失败")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
