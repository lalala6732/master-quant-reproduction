# -*- coding: utf-8 -*-
"""
build_alpha158.py —— 全量 Alpha158 因子计算（2008–2022，按年分块落盘）

为什么用独立脚本而不是 notebook cell：
    全量约 11 小时，notebook 内核一旦重启就前功尽弃；
    脚本按年存盘 + 跳过已有年份，中途断了重开能接着跑（断点续跑）。

用法（在项目根目录执行）：
    只跑 2008 年验证：  python code\build_alpha158.py --years 2008
    跑全部剩余年份：    python code\build_alpha158.py

产物：
    data\alpha158\2008.pkl ... 2022.pkl   每年一个文件，约 7 万行 × 158 列
    data\alpha158_build.log               运行日志，窗口关了也能查进度
"""
import argparse
import os
import time
from datetime import datetime

import qlib
from qlib.constant import REG_CN
from qlib.data import D
from qlib.contrib.data.loader import Alpha158DL

# ---------- 路径与常量 ----------
def _default_qlib_dir():
    """解析 qlib 行情目录，优先级：环境变量 QLIB_DIR > 项目内 data/qlib_bin > 本机原有路径。

    data/qlib_bin 是网盘数据包解压后的标准位置，因此他人克隆仓库后无需配置环境变量。
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for candidate in (
        os.path.join(root, "data", "qlib_bin"),                         # 网盘包解压后的位置
        r"D:\量化投资课程\Chapter_2_case\Chapter_2_case\qlib_bin",   # 原作者本机位置
    ):
        if os.path.isdir(candidate):
            return candidate
    return os.path.join(root, "data", "qlib_bin")                       # 都不存在时给出标准位置


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QLIB_DIR = os.environ.get("QLIB_DIR") or _default_qlib_dir()
OUT_DIR = os.path.join(ROOT, "data", "alpha158")
LOG_FILE = os.path.join(ROOT, "data", "alpha158_build.log")
ALL_YEARS = list(range(2008, 2023))   # 2008~2022 共 15 年


def log(msg):
    """一句话同时打到屏幕和写进日志文件。flush=True 保证实时显示，不攒缓冲。"""
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main(years):
    os.makedirs(OUT_DIR, exist_ok=True)
    # kernels=1：强制单进程，Windows 下多进程实测会死锁（Block 1 的坑）
    qlib.init(provider_uri=QLIB_DIR, region=REG_CN, kernels=1)
    # 158 条表达式，和 notebook Block 2-B 拿到的是同一份
    fields, names = Alpha158DL.get_feature_config()
    log(f"启动，本次计划年份：{years}")

    costs = []   # 记录每年耗时，用于估计剩余时间
    for year in years:
        path = os.path.join(OUT_DIR, f"{year}.pkl")

        # ---- 断点续跑：这一年的产物已存在就跳过 ----
        if os.path.exists(path):
            log(f"{year} 已存在，跳过")
            continue

        t0 = time.time()
        # 与 Block 2-D 完全相同的调用，只是时间范围换成一整年。
        # qlib 会自动向前补滚动窗口（Block 2-A 已验证），所以按年单独算不会缺窗口。
        df = D.features(
            D.instruments("csi300"), fields,
            start_time=f"{year}-01-01", end_time=f"{year}-12-31",
        )
        # 先算完再写盘：计算中途出错不会留下半个文件，下次重跑这一年即可
        df.to_pickle(path)

        # ---- 每年的体检报告：形状 / 缺失率 / 耗时 ----
        cost = time.time() - t0
        costs.append(cost)
        na = float(df.isna().mean().mean())
        log(f"{year} 完成：形状 {df.shape}，缺失率 {na:.4f}，耗时 {cost/60:.1f} 分钟")

        # 用已完成年份的平均耗时，估计剩余还要多久
        remain = [y for y in years if not os.path.exists(os.path.join(OUT_DIR, f"{y}.pkl"))]
        if remain:
            eta = sum(costs) / len(costs) * len(remain) / 60
            log(f"    剩余 {len(remain)} 年，预计还需 {eta:.0f} 分钟")

    done_all = all(os.path.exists(os.path.join(OUT_DIR, f"{y}.pkl")) for y in ALL_YEARS)
    log("15 年全部完成，可以进 Block 5-B" if done_all else "本次指定的年份已跑完")


if __name__ == "__main__":
    # Windows 下 qlib 脚本必须加这个保护，防止子进程重复执行主模块
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=ALL_YEARS,
                        help="要算的年份，如 --years 2008；默认全部（自动跳过已有年份）")
    args = parser.parse_args()
    main(args.years)
