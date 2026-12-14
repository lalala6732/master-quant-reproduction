# -*- coding: utf-8 -*-
"""
build_ext.py —— 把 MASTER 的数据管线外推到 2023-2026（最新年份）

这个脚本解决老师提的两个问题：
    A) 2020 年训练的模型，放到 2023-2026 还灵不灵？（frozen 模式）
    B) 用最近年份重新训练，原来的结论还成不成立？（retrain 模式）

两种模式的区别只在「标准化统计量用哪一段」和「数据集切分」：
    frozen  : 标准化统计量仍用 2008-01-01 ~ 2020-03-31（与旧模型完全一致），
              只构造 2023-01 ~ 2026-09 的数据集，用来做纯样本外预测。
    retrain : 标准化统计量用 2008-01-01 ~ 2023-12-31（训练段），
              切分 train 2008~2023 / valid 2024H1 / test 2024-07~2026-09。

防前视三条（与论文一致，答辩会被问）：
    1. 标准化只用训练段统计量（中位数 + MAD），测试段不参与；
    2. 股票池用 qlib 当日真实成分名单（D.instruments）；
    3. 标签 Ref($close,-N)/Ref($close,-1)-1：t+1 收盘买、t+N 收盘卖，特征止于 t。

产物（都在 data/ext/ 下）：
    label_{5,10,20}d_{universe}.pkl      全区间标签
    panel_{universe}_{mode}.pkl          标准化后的 222 维大表
    {universe}_{mode}/dl_{seg}.pkl       DailyWindowDataset，可直接喂官方模型
    build_ext.log                        日志（断了能看进度）

用法：
    # A. 冻结外推（先跑 CSI300，约 15 分钟）
    python code/build_ext.py --universe csi300 --mode frozen

    # B. 最新重训（CSI300 约 20 分钟，CSI800 约 1.5 小时）
    python code/build_ext.py --universe csi800 --mode retrain

    # 只跑某一步（断点续跑）
    python code/build_ext.py --universe csi300 --mode frozen --steps alpha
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

# ---------------- 全局常量 ----------------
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
EXT_DIR = os.path.join(ROOT, "data", "ext")
LOG_FILE = os.path.join(EXT_DIR, "build_ext.log")

DATA_END = "2026-09-16"                       # 本地 qlib 日历最后一天
NEW_START_YEAR = 2023                         # 新增数据的起始年份
ALL_YEARS = list(range(2008, 2027))           # 2026 只取到 09-16
WINDOW = 8                                    # 与论文一致：回看 8 天

# 不同模式的标准化截止日 & 数据集切分
MODES = {
    "frozen": {
        # 旧模型训练时只见过 2020-03-31 之前的数据，标准化必须沿用同一套统计量
        "norm_end": "2020-03-31",
        "segments": {"test": ("2023-01-02", DATA_END)},
    },
    "retrain": {
        # 重新训练时，训练段延长到 2023 年底，统计量随之更新
        "norm_end": "2023-12-31",
        "segments": {
            "train": ("2008-01-01", "2023-12-31"),
            "valid": ("2024-01-01", "2024-06-30"),
            "test": ("2024-07-01", DATA_END),
        },
    },
}

# 标签：未来 N 日收益。t+1 买入、t+N 卖出，与原文 5 日标签口径一致
LABEL_EXPR = "Ref($close,-{n}) / Ref($close,-1) - 1"

# Alpha158 年度缓存放在原来的位置，新算的年份直接追加，避免重复计算
ALPHA_DIRS = {
    "csi300": os.path.join(ROOT, "data", "alpha158"),
    "csi800": os.path.join(ROOT, "data", "csi800", "alpha158"),
}

sys.path.insert(0, os.path.join(ROOT, "code"))
from master_dataset import DailyWindowDataset  # noqa: E402


def log(msg):
    """打印并落盘，后台跑也能随时查进度。"""
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    os.makedirs(EXT_DIR, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def init_qlib():
    # kernels=1：Windows 上多进程读 qlib 容易挂起，单进程更稳
    qlib.init(provider_uri=QLIB_DIR, region=REG_CN, kernels=1)


# ============================================================
# ① Alpha158：补算 2023-2026（已有年份直接跳过）
# ============================================================
def step_alpha(universe):
    alpha_dir = ALPHA_DIRS[universe]
    os.makedirs(alpha_dir, exist_ok=True)
    fields, _ = Alpha158DL.get_feature_config()
    log(f"[alpha] {universe} 启动，已有年份会跳过；新算 {NEW_START_YEAR}-2026")

    for y in ALL_YEARS:
        path = os.path.join(alpha_dir, f"{y}.pkl")
        if os.path.exists(path):
            continue
        # 2026 是不完整年份，只取到日历最后一天
        start = f"{y}-01-01"
        end = DATA_END if y == 2026 else f"{y}-12-31"
        t0 = time.time()
        df = D.features(D.instruments(universe), fields, start_time=start, end_time=end)
        df.to_pickle(path)          # 先算完再落盘，避免留下半个文件
        log(f"[alpha] {y} 完成：{df.shape}，缺失率 {df.isna().mean().mean():.4f}，"
            f"{(time.time()-t0)/60:.1f} 分钟")
        del df
        gc.collect()


# ============================================================
# ② 标签：一次算 5 / 10 / 20 日三种，供「长持有期」实验使用
# ============================================================
def step_label(universe):
    total_time = time.time()
    for n in (5, 10, 20):
        path = os.path.join(EXT_DIR, f"label_{n}d_{universe}.pkl")
        if os.path.exists(path):
            log(f"[label] {n} 日标签已存在，跳过")
            continue
        t0 = time.time()
        lab = D.features(D.instruments(universe), [LABEL_EXPR.format(n=n)],
                         start_time="2008-01-01", end_time=DATA_END)
        lab.columns = ["label"]
        lab.to_pickle(path)
        log(f"[label] {n} 日完成：{lab.shape}，缺失率 {lab['label'].isna().mean():.4f}，"
            f"{(time.time()-t0)/60:.1f} 分钟")
        del lab
        gc.collect()
    log(f"[label] 全部完成，共 {(time.time()-total_time)/60:.1f} 分钟")


# ============================================================
# ③ 市场 63 维：指数级特征，与股票池无关，两种模式共用一份
# ============================================================
def market_exprs(idx):
    """单个指数的 21 条表达式：1 条日收益 + 5 个窗口 × (均值/标准差/成交额比/成交额波动)。"""
    ret = "$close/Ref($close,1)-1"
    exprs = [f"Mask({ret},'{idx}')"]
    for d in [5, 10, 20, 30, 60]:
        exprs.append(f"Mask(Mean({ret},{d}),'{idx}')")
        exprs.append(f"Mask(Std({ret},{d}),'{idx}')")
        exprs.append(f"Mask(Mean($amount,{d})/$amount,'{idx}')")
        exprs.append(f"Mask(Std($amount,{d})/$amount,'{idx}')")
    return exprs


def step_market():
    path = os.path.join(ROOT, "data", "market_63_full.pkl")
    if os.path.exists(path):
        log("[market] 已存在，跳过")
        return
    t0 = time.time()
    parts = []
    for idx in ["SH000300", "SH000905", "SH000906"]:
        df = D.features([idx], market_exprs(idx),
                        start_time="2008-01-01", end_time=DATA_END)
        df = df.droplevel("instrument")                    # 只保留日期索引
        df.columns = [f"{idx}_{i:02d}" for i in range(df.shape[1])]
        parts.append(df)
    market = pd.concat(parts, axis=1)
    assert market.notna().all().all(), "市场特征有缺失，检查指数行情覆盖"
    market.to_pickle(path)
    log(f"[market] 完成：{market.shape}，{market.index.min().date()} ~ "
        f"{market.index.max().date()}，{(time.time()-t0)/60:.1f} 分钟")


# ============================================================
# ④ Panel：拼 222 维 + 只用训练段统计量做 RobustZScoreNorm
# ============================================================
def step_panel(universe, mode):
    cfg = MODES[mode]
    out = os.path.join(EXT_DIR, f"panel_{universe}_{mode}.pkl")
    if os.path.exists(out):
        log(f"[panel] {out} 已存在，跳过")
        return

    alpha_dir = ALPHA_DIRS[universe]
    log(f"[panel] {universe}/{mode} 开始合并 Alpha158（norm_end={cfg['norm_end']}）")
    parts = []
    for y in ALL_YEARS:
        p = os.path.join(alpha_dir, f"{y}.pkl")
        if not os.path.exists(p):
            raise RuntimeError(f"缺 {y} 年 Alpha158：{p}")
        # 逐块转 float32，把内存峰值压掉一半（CSI800 全量接近 300 万行）
        parts.append(pd.read_pickle(p).astype(np.float32))
    feat = pd.concat(parts).sort_index()
    del parts
    gc.collect()
    log(f"[panel] Alpha158 合并完成：{feat.shape}")

    # 市场特征按日期对齐，再平铺到 (股票, 日期) 两级索引
    market = pd.read_pickle(os.path.join(ROOT, "data", "market_63_full.pkl"))
    dts = feat.index.get_level_values("datetime")
    mkt = market.reindex(dts)
    assert mkt.notna().all().all(), "市场特征与行情日期对不上"
    mkt.index = feat.index

    lab = pd.read_pickle(os.path.join(EXT_DIR, f"label_5d_{universe}.pkl"))
    lab = lab.reindex(feat.index)

    feat.columns = [f"f{i}" for i in range(feat.shape[1])]
    mkt.columns = [f"m{i}" for i in range(mkt.shape[1])]
    lab.columns = ["label"]
    panel = pd.concat([feat, mkt, lab], axis=1).astype(np.float32)
    del feat, mkt, lab, market
    gc.collect()
    log(f"[panel] 拼装完成：{panel.shape}")

    # ---- 关键防前视：标准化统计量只用 norm_end 之前的样本 ----
    feat_cols = [c for c in panel.columns if c != "label"]
    train_mask = np.asarray(panel.index.get_level_values("datetime") <= pd.Timestamp(cfg["norm_end"]))
    log(f"[panel] 统计量样本数：{int(train_mask.sum())} 行（截至 {cfg['norm_end']}）")

    # 分块标准化：每次 20 列，控制内存峰值
    CHUNK = 20
    for i in range(0, len(feat_cols), CHUNK):
        cols = feat_cols[i:i + CHUNK]
        sub = panel.loc[train_mask, cols]
        median = sub.median()
        scale = ((sub - median).abs().median() * 1.4826).replace(0, 1.0)
        del sub
        panel[cols] = ((panel[cols] - median) / scale).clip(-3, 3).fillna(0)
        gc.collect()
    log(f"[panel] 标准化完成，范围 {panel[feat_cols].min().min():.3f} ~ "
        f"{panel[feat_cols].max().max():.3f}")

    # frozen 模式只需要最近几年的行，切掉老数据可以省磁盘和内存
    if mode == "frozen":
        keep = panel.index.get_level_values("datetime") >= pd.Timestamp("2022-12-01")
        panel = panel.loc[keep]
        log(f"[panel] frozen 模式只保留 2022-12 之后：{panel.shape}")

    panel.to_pickle(out)
    log(f"[panel] 已保存 {out}，{os.path.getsize(out)/1024**2:.0f} MB")
    del panel
    gc.collect()


# ============================================================
# ⑤ 数据集：按窗口 8 天切片，供官方 DailyBatchSamplerRandom 使用
# ============================================================
def step_dataset(universe, mode, label_days=5):
    cfg = MODES[mode]
    out_dir = os.path.join(EXT_DIR, f"{universe}_{mode}")
    os.makedirs(out_dir, exist_ok=True)

    panel = pd.read_pickle(os.path.join(EXT_DIR, f"panel_{universe}_{mode}.pkl")).sort_index()
    # 非 5 日标签时，把最后一列换成对应天数的标签（特征完全相同）
    if label_days != 5:
        lab = pd.read_pickle(os.path.join(EXT_DIR, f"label_{label_days}d_{universe}.pkl"))
        panel = panel.copy()
        panel["label"] = lab.reindex(panel.index)["label"].astype(np.float32)

    values = panel.to_numpy(dtype=np.float32)
    dts = panel.index.get_level_values("datetime")
    inst = panel.index.get_level_values("instrument")
    label_arr = panel["label"].to_numpy()
    seq = panel.groupby(level="instrument").cumcount().to_numpy()   # 每只股票的第几行
    offsets = np.arange(-(WINDOW - 1), 1)

    for name, (s, e) in cfg["segments"].items():
        # 窗口必须完整：seq >= WINDOW-1 保证每只股票有前 7 天
        in_seg = (dts >= pd.Timestamp(s)) & (dts <= pd.Timestamp(e))
        pos = np.where(in_seg & (seq >= WINDOW - 1))[0]
        if name == "train":
            pos = pos[~np.isnan(label_arr[pos])]     # 官方 DropnaLabel：训练不吃 NaN 标签

        # 同一天内按股票代码排序、按日期分组连续（官方按天切 batch 依赖这个顺序）
        order = np.lexsort((inst[pos], dts[pos]))
        pos = pos[order]
        idx = panel.index[pos]

        # 只把用到的行抽出来，减小 pickle 体积
        used = np.unique((pos[:, None] + offsets[None, :]).ravel())
        remap = np.full(len(values), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        ds = DailyWindowDataset(values=values[used], sample_pos=remap[pos],
                                index=idx, window=WINDOW)

        suffix = "" if label_days == 5 else f"_{label_days}d"
        path = os.path.join(out_dir, f"dl_{name}{suffix}.pkl")
        with open(path, "wb") as f:
            pickle.dump(ds, f)
        log(f"[dataset] {universe}/{mode} {name}{suffix}: {len(ds)} 样本，"
            f"{idx.get_level_values('datetime').nunique()} 交易日，"
            f"{dts[pos].min().date()} ~ {dts[pos].max().date()}，"
            f"底表 {ds.values.shape}，{os.path.getsize(path)/1024**2:.0f} MB")
        del ds
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["csi300", "csi800"], required=True)
    parser.add_argument("--mode", choices=["frozen", "retrain"], required=True)
    parser.add_argument("--steps", default="alpha,label,market,panel,dataset")
    parser.add_argument("--label_days", type=int, default=5)
    args = parser.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    os.makedirs(EXT_DIR, exist_ok=True)
    init_qlib()
    log(f"===== 开始 {args.universe}/{args.mode}，步骤 {steps}，标签 {args.label_days} 日 =====")

    if "market" in steps:
        step_market()
    if "alpha" in steps:
        step_alpha(args.universe)
    if "label" in steps:
        step_label(args.universe)
    if "panel" in steps:
        step_panel(args.universe, args.mode)
    if "dataset" in steps:
        step_dataset(args.universe, args.mode, args.label_days)

    log("===== 完成 =====")


if __name__ == "__main__":
    main()
