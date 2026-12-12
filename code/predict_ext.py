# -*- coding: utf-8 -*-
"""
predict_ext.py —— 在新构建的数据集上做预测（不训练）

用途：
    1) frozen 模式：加载 2020 年前训练的旧权重，预测 2023-2026，检验模型是否衰减；
    2) retrain 模式：加载新训练的权重，在 2024-07~2026-09 样本外预测。

输出：
    data/ext/pred_{tag}.pkl          pd.Series，索引 (instrument, datetime)，值是预测分数
    data/ext/metrics_{tag}.pkl       全区间与分年度 IC / ICIR / RankIC / RankICIR

用法：
    # 旧模型外推到最新年份（CSI300 基线 ep9）
    python code/predict_ext.py --universe csi300 --mode frozen \
        --ckpt data/master/ckpt/master_ep9.pkl --tag csi300_frozen_mse

    # IC 改进模型外推
    python code/predict_ext.py --universe csi300 --mode frozen \
        --ckpt model/csi300_ic_ep9.pkl --tag csi300_frozen_ic
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "MASTER-master"))
sys.path.insert(0, os.path.join(ROOT, "code"))
from master import MASTERModel  # noqa: E402
from train_ext import apply_ablation  # noqa: E402  消融模型预测时必须同步替换模块

EXT_DIR = os.path.join(ROOT, "data", "ext")


def build_model(universe: str):
    """复刻训练时的超参，beta 与论文一致：CSI300 用 5，CSI800 用 2。"""
    return MASTERModel(
        d_feat=158, d_model=256, t_nhead=4, s_nhead=2,
        T_dropout_rate=0.5, S_dropout_rate=0.5,
        beta=5 if universe == "csi300" else 2,
        gate_input_start_index=158, gate_input_end_index=221,
        n_epochs=10, lr=1e-5, GPU=0, seed=0, train_stop_loss_thred=0.95,
        save_path=EXT_DIR, save_prefix=universe,
    )


def calc_ic(pred: pd.Series, label: pd.Series):
    """逐日 IC / RankIC：先把 pred 与 label 按日期对齐，再算截面相关。"""
    df = pd.concat([pred.rename("pred"), label.rename("label")], axis=1).dropna()
    out = []
    for dt, g in df.groupby(level="datetime"):
        if len(g) < 20:            # 当天股票太少，相关系数没意义
            continue
        out.append({
            "datetime": dt,
            "IC": g["pred"].corr(g["label"]),                       # Pearson
            "RIC": g["pred"].corr(g["label"], method="spearman"),   # Spearman
        })
    daily = pd.DataFrame(out).set_index("datetime").sort_index()
    return daily


def summarize(daily: pd.DataFrame):
    """ICIR 口径与官方一致：均值 / 总体标准差（ddof=0）。"""
    def _m(s):
        return float(s.mean() / s.std(ddof=0)) if s.std(ddof=0) > 0 else np.nan

    return {
        "days": int(len(daily)),
        "IC": float(daily["IC"].mean()), "ICIR": _m(daily["IC"]),
        "RIC": float(daily["RIC"].mean()), "RICIR": _m(daily["RIC"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", choices=["csi300", "csi800"], required=True)
    ap.add_argument("--mode", choices=["frozen", "retrain"], required=True)
    ap.add_argument("--ckpt", required=True, help="相对项目根目录或绝对路径")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--label_days", type=int, default=5)
    ap.add_argument("--ablate", default="none", choices=["none", "gate", "S", "T"],
                    help="与训练时一致的架构消融；加载无门控等消融权重时必须指定")
    a = ap.parse_args()

    out_dir = os.path.join(EXT_DIR, f"{a.universe}_{a.mode}")
    test_path = os.path.join(out_dir, "dl_test.pkl" if a.label_days == 5
                             else f"dl_test_{a.label_days}d.pkl")
    with open(test_path, "rb") as f:
        dl_test = pickle.load(f)
    print(f"测试集样本 {len(dl_test)}", flush=True)

    ckpt = a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt)
    model = build_model(a.universe)
    apply_ablation(model, a.ablate)
    model.model.load_state_dict(torch.load(ckpt, map_location=model.device))
    model.model.eval()
    model.fitted = 9          # 官方 predict 里会读这个字段，数字是"第几轮"的展示用

    t0 = time.time()
    pred, metrics = model.predict(dl_test)
    print(f"预测完成：{len(pred)} 条，{(time.time()-t0)/60:.1f} 分钟", flush=True)

    pred.to_pickle(os.path.join(EXT_DIR, f"pred_{a.tag}.pkl"))

    # ---- 分年度统计：回答"模型在哪一年失效" ----
    panel = pd.read_pickle(os.path.join(EXT_DIR, f"panel_{a.universe}_{a.mode}.pkl"))
    if a.label_days != 5:
        lab = pd.read_pickle(os.path.join(EXT_DIR, f"label_{a.label_days}d_{a.universe}.pkl"))
        label = lab.reindex(panel.index)["label"]
    else:
        label = panel["label"]

    daily = calc_ic(pred, label)
    daily.to_pickle(os.path.join(EXT_DIR, f"daily_ic_{a.tag}.pkl"))

    rows = {"ALL": summarize(daily)}
    for y, g in daily.groupby(daily.index.year):
        rows[str(y)] = summarize(g)

    print("\n分年度指标：")
    print(pd.DataFrame(rows).T.round(4), flush=True)
    pickle.dump(rows, open(os.path.join(EXT_DIR, f"metrics_{a.tag}.pkl"), "wb"))


if __name__ == "__main__":
    main()
