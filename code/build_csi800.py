# -*- coding: utf-8 -*-
"""
build_csi800.py —— 为 CSI800 复现构建数据集（完全对齐 CSI300 管线）

为什么要单独写脚本：
    Alpha158 全量计算耗时约 1.5~2 小时，notebook 内核一重启就前功尽弃；
    脚本按年落盘、跳过已完成年份，断了能续跑。

与 notebook 01 的对应关系（逐块复刻，口径完全一致）：
    ① Alpha158：D.features(D.instruments("csi800"), 158 条表达式)，按年存
    ② 标签：Ref($close,-5)/Ref($close,-1)-1，同样按 csi800 每日成分取
    ③ 市场 63 维：直接复用 data/market_63.pkl（指数级特征，与股票池无关）
    ④ 拼成 222 维 panel，RobustZScoreNorm（统计量只用 2008-01-01~2020-03-31）
    ⑤ 按论文切分 train/valid/test，构造 DailyWindowDataset

产物：
    data/csi800/alpha158/{year}.pkl
    data/csi800/label_5d.pkl
    data/csi800/panel_222.pkl
    data/csi800/master/csi800_dl_{train,valid,test}.pkl
    data/csi800/build.log

用法：
    python code/build_csi800.py                 # 全流程（自动跳过已完成年份）
    python code/build_csi800.py --steps alpha   # 只算 Alpha158
"""
import argparse
import gc
import os
import pickle
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

# ---------------- 常量 ----------------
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


QLIB_DIR = os.environ.get("QLIB_DIR") or _default_qlib_dir()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "csi800")
ALPHA_DIR = os.path.join(OUT, "alpha158")
DS_OUT = os.path.join(OUT, "master")
LOG_FILE = os.path.join(OUT, "build.log")

UNIVERSE = "csi800"
YEARS = list(range(2008, 2023))
LABEL_EXPR = "Ref($close, -5) / Ref($close, -1) - 1"
TRAIN_END = pd.Timestamp("2020-03-31")
WINDOW = 8
SEGMENTS = {
    "train": ("2008-01-01", "2020-03-31"),
    "valid": ("2020-04-01", "2020-06-30"),
    "test": ("2020-07-01", "2022-12-31"),
}

# Dataset 类在 code/ 下，pickle 存取都要能找到
sys.path.insert(0, os.path.join(ROOT, "code"))
from master_dataset import DailyWindowDataset  # noqa: E402


def log(msg):
    """同时打印并写入日志，后台跑也能查进度。"""
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def init_qlib():
    os.makedirs(ALPHA_DIR, exist_ok=True)
    os.makedirs(DS_OUT, exist_ok=True)
    qlib.init(provider_uri=QLIB_DIR, region=REG_CN, kernels=1)


def step_alpha():
    """① 按年计算 Alpha158（csi800 每日成分股）。断点续跑：已有年份直接跳过。"""
    fields, _ = Alpha158DL.get_feature_config()
    log(f"Alpha158 启动，共 {len(YEARS)} 年，表达式 {len(fields)} 条")
    for y in YEARS:
        path = os.path.join(ALPHA_DIR, f"{y}.pkl")
        if os.path.exists(path):
            log(f"{y} 已存在，跳过")
            continue
        t0 = time.time()
        df = D.features(D.instruments(UNIVERSE), fields,
                        start_time=f"{y}-01-01", end_time=f"{y}-12-31")
        df.to_pickle(path)  # 先算完再写盘，避免半个文件
        log(f"{y} 完成：形状 {df.shape}，缺失率 {df.isna().mean().mean():.4f}，"
            f"耗时 {(time.time()-t0)/60:.1f} 分钟")
        del df
        gc.collect()


def step_label():
    """② 计算 5 日收益标签（csi800 每日成分股）。"""
    path = os.path.join(OUT, "label_5d.pkl")
    if os.path.exists(path):
        log("标签已存在，跳过")
        return
    t0 = time.time()
    label = D.features(D.instruments(UNIVERSE), [LABEL_EXPR],
                       start_time="2008-01-01", end_time="2022-12-30")
    label.columns = ["label"]
    label.to_pickle(path)
    log(f"标签完成：形状 {label.shape}，缺失率 {label['label'].isna().mean():.4f}，"
        f"耗时 {(time.time()-t0)/60:.1f} 分钟")


def step_panel():
    """③ 拼 222 维 panel + RobustZScoreNorm（分块处理，控制内存峰值）。"""
    path = os.path.join(OUT, "panel_222.pkl")
    if os.path.exists(path):
        log("panel 已存在，跳过")
        return

    missing = [y for y in YEARS if not os.path.exists(os.path.join(ALPHA_DIR, f"{y}.pkl"))]
    if missing:
        raise RuntimeError(f"Alpha158 还没算完，缺年份：{missing}")

    log("开始合并 Alpha158 年度文件")
    parts = []
    for y in YEARS:
        df = pd.read_pickle(os.path.join(ALPHA_DIR, f"{y}.pkl"))
        parts.append(df)
        log(f"  读入 {y}: {df.shape}")
    feat = pd.concat(parts)
    del parts
    gc.collect()
    feat = feat.sort_index()
    log(f"Alpha158 合并完成：{feat.shape}")

    market = pd.read_pickle(os.path.join(ROOT, "data", "market_63.pkl"))
    label = pd.read_pickle(os.path.join(OUT, "label_5d.pkl"))
    dts = feat.index.get_level_values("datetime")

    mkt = market.reindex(dts)
    assert mkt.notna().all().all(), "市场特征有缺失，检查 market_63.pkl 的日期覆盖"
    mkt.index = feat.index

    lab = label.reindex(feat.index)

    feat.columns = [f"f{i}" for i in range(158)]
    mkt.columns = [f"m{i}" for i in range(63)]
    lab.columns = ["label"]

    panel = pd.concat([feat, mkt, lab], axis=1).astype(np.float32)
    del feat, mkt, lab, market, label
    gc.collect()
    log(f"panel 拼装完成：{panel.shape}")

    # ---- RobustZScoreNorm：中位数/MAD 只用训练期（防未来信息泄漏）----
    feat_cols = [c for c in panel.columns if c != "label"]
    train_mask = np.asarray(panel.index.get_level_values("datetime") <= TRAIN_END)

    # 分块标准化：每次只取 20 列，避免一次性复制 2.6GB
    CHUNK = 20
    for i in range(0, len(feat_cols), CHUNK):
        cols = feat_cols[i:i + CHUNK]
        sub = panel.loc[train_mask, cols]
        median = sub.median()
        scale = (sub - median).abs().median() * 1.4826
        scale = scale.replace(0, 1.0)
        del sub
        panel[cols] = ((panel[cols] - median) / scale).clip(-3, 3).fillna(0)
        log(f"  标准化列 {i+1}~{min(i+CHUNK, len(feat_cols))} 完成")
        gc.collect()

    log(f"标准化后特征范围：{panel[feat_cols].min().min():.3f} ~ {panel[feat_cols].max().max():.3f}")
    panel.to_pickle(path)
    log(f"panel 已保存：{path}，{os.path.getsize(path)/1024**3:.2f} GB")
    del panel
    gc.collect()


def step_dataset():
    """④ 按论文切分并构造 DailyWindowDataset。"""
    panel = pd.read_pickle(os.path.join(OUT, "panel_222.pkl")).sort_index()
    values = panel.to_numpy(dtype=np.float32)
    dts = panel.index.get_level_values("datetime")
    label_arr = panel["label"].to_numpy()
    seq = panel.groupby(level="instrument").cumcount().to_numpy()  # 每只股票第几行
    offsets = np.arange(-(WINDOW - 1), 1)

    for name, (s, e) in SEGMENTS.items():
        in_seg = (dts >= pd.Timestamp(s)) & (dts <= pd.Timestamp(e))
        pos = np.where(in_seg & (seq >= WINDOW - 1))[0]
        if name == "train":
            pos = pos[~np.isnan(label_arr[pos])]  # DropnaLabel
        # 同一天内按股票排序、日期分组连续（官方按天采样器要求）
        order = np.lexsort((panel.index.get_level_values("instrument")[pos], dts[pos]))
        pos = pos[order]
        idx = panel.index[pos]

        used = np.unique((pos[:, None] + offsets[None, :]).ravel())
        remap = np.full(len(values), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        ds = DailyWindowDataset(values=values[used], sample_pos=remap[pos],
                                index=idx, window=WINDOW)
        path = os.path.join(DS_OUT, f"csi800_dl_{name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(ds, f)
        log(f"{name}: {len(ds)} 样本，{idx.get_level_values('datetime').nunique()} 交易日，"
            f"{dts[pos].min().date()} ~ {dts[pos].max().date()}，"
            f"底表 {ds.values.shape}，{os.path.getsize(path)/1024**2:.1f} MB")
        del ds
        gc.collect()


def main(steps):
    init_qlib()
    log(f"===== 开始，步骤：{steps} =====")
    if "alpha" in steps:
        step_alpha()
    if "label" in steps:
        step_label()
    if "panel" in steps:
        step_panel()
    if "dataset" in steps:
        step_dataset()
    log("===== 全部完成 =====")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=str, default="alpha,label,panel,dataset")
    args = parser.parse_args()
    main([s.strip() for s in args.steps.split(",") if s.strip()])
