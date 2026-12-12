# -*- coding: utf-8 -*-
"""
eval_ext.py —— 新版预测的完整诊断（不训练、不回测，纯读 pkl）

一次输出四类证据，论文/答辩都能直接用：
    1) 分年度 IC / ICIR：回答「模型在哪一年失效」；
    2) 尾部质量：每天买预测前 30 只，看平均真实收益、与事后最优 30 只的重合率；
    3) 十分层单调性：按预测分 10 组，看 Q10-Q1 多空价差（排序质量）；
    4) 换手代理：相邻两日 top30 名单的重合变化（不做回测也能先看一眼）。

用法：
    python code/eval_ext.py --universe csi300 --mode frozen \
        --tags csi300_frozen_mse,csi300_frozen_ic

产物：data/ext/eval_{mode}_{universe}.csv
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "ext")


def load_label(universe, mode, label_days):
    panel = pd.read_pickle(os.path.join(EXT, f"panel_{universe}_{mode}.pkl"))
    if label_days == 5:
        return panel["label"]
    lab = pd.read_pickle(os.path.join(EXT, f"label_{label_days}d_{universe}.pkl"))
    return lab.reindex(panel.index)["label"]


def summarize_tag(tag, label, label_days):
    pred = pd.read_pickle(os.path.join(EXT, f"pred_{tag}.pkl"))
    df = pd.concat([pred.rename("pred"), label.rename("label")], axis=1).dropna()

    daily, rows = [], []
    prev_top = None
    for dt, g in df.groupby(level="datetime"):
        if len(g) < 60:
            prev_top = None
            continue
        ic = g["pred"].corr(g["label"])
        ric = g["pred"].corr(g["label"], method="spearman")

        # 尾部质量：真正会买入的 30 只 vs 事后最优 30 只
        pick = g.nlargest(30, "pred")
        best = g.nlargest(30, "label")
        pick_codes = set(pick.index.get_level_values("instrument"))
        best_codes = set(best.index.get_level_values("instrument"))
        overlap = len(pick_codes & best_codes) / 30.0

        # 十分层：Q10 为预测最高组，Q1 最低组
        q = pd.qcut(g["pred"].rank(method="first"), 10, labels=False)
        grp = g.groupby(q)["label"].mean()

        # 换手代理：相邻两日 top30 名单的重合比例（越低越换手）
        cur_top = pick_codes
        overlap_prev = np.nan if prev_top is None else len(cur_top & prev_top) / 30.0
        prev_top = cur_top

        daily.append({"datetime": dt, "IC": ic, "RIC": ric,
                      "tail_ret": pick["label"].mean(),
                      "best_ret": best["label"].mean(),
                      "all_ret": g["label"].mean(),
                      "hit": overlap, "top30_overlap": overlap_prev,
                      **{f"Q{i+1}": grp.get(i, np.nan) for i in range(10)}})

    d = pd.DataFrame(daily).set_index("datetime").sort_index()
    d.to_pickle(os.path.join(EXT, f"daily_eval_{tag}.pkl"))

    def _icir(s):
        return float(s.mean() / s.std(ddof=0)) if s.std(ddof=0) > 0 else np.nan

    rows.append({
        "模型": tag, "区间": "ALL", "天数": len(d),
        "IC": d["IC"].mean(), "ICIR": _icir(d["IC"]),
        "RIC": d["RIC"].mean(), "RankICIR": _icir(d["RIC"]),
        "买入30只收益": d["tail_ret"].mean(), "全市场收益": d["all_ret"].mean(),
        "尾部超额": (d["tail_ret"] - d["all_ret"]).mean(),
        "命中率": d["hit"].mean(),
        "Q10-Q1": (d["Q10"] - d["Q1"]).mean(),
        "top30稳定性": d["top30_overlap"].mean(),
    })
    for y, g in d.groupby(d.index.year):
        rows.append({
            "模型": tag, "区间": str(y), "天数": len(g),
            "IC": g["IC"].mean(), "ICIR": _icir(g["IC"]),
            "RIC": g["RIC"].mean(), "RankICIR": _icir(g["RIC"]),
            "买入30只收益": g["tail_ret"].mean(), "全市场收益": g["all_ret"].mean(),
            "尾部超额": (g["tail_ret"] - g["all_ret"]).mean(),
            "命中率": g["hit"].mean(),
            "Q10-Q1": (g["Q10"] - g["Q1"]).mean(),
            "top30稳定性": g["top30_overlap"].mean(),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", choices=["csi300", "csi800"], required=True)
    ap.add_argument("--mode", choices=["frozen", "retrain"], required=True)
    ap.add_argument("--tags", required=True, help="逗号分隔的预测 tag")
    ap.add_argument("--label_days", type=int, default=5)
    a = ap.parse_args()

    label = load_label(a.universe, a.mode, a.label_days)
    rows = []
    for tag in a.tags.split(","):
        p = os.path.join(EXT, f"pred_{tag}.pkl")
        if not os.path.exists(p):
            print("跳过（无预测文件）", tag)
            continue
        rows += summarize_tag(tag, label, a.label_days)

    if not rows:
        return
    res = pd.DataFrame(rows)
    out = os.path.join(EXT, f"eval_{a.mode}_{a.universe}.csv")
    res.to_csv(out, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print("\n已保存", out)


if __name__ == "__main__":
    main()
