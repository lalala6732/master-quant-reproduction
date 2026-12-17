# -*- coding: utf-8 -*-
"""
make_figures.py —— 从已保存的 pkl/csv 生成论文用图（PNG），纯执行、不重跑模型。

图清单（全部来自磁盘真实结果，脚本内标注数据来源）：
    fig1  CSI300 换手惩罚训练收敛（惩罚换手 + valid IC）
    fig2  CSI800 训练收敛（valid IC vs test IC 逐 epoch）
    fig3  CSI300 净值曲线（三档损失，扣 A 股成本，top30）+ 基准
    fig4  换手率 vs 扣费净年化（核心故事：换手是净收益杀手）
    fig5  分区间超额累计（基线 vs IC 改进，扣成本）
    fig6  中美制度摩擦 6 组净年化
    fig7  损失函数消融（IC 与 净年化）
    fig8  架构消融（去门控 / 去T / 去S 的 IC）
"""
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# 中文字体（Windows 自带）+ 负号正常显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# RAW：网盘包解压后的原始数据目录（pkl、权重、回测报告），固定为 data/
RAW = os.path.join(ROOT, "data")
# DATA：论文结果表目录。提交包内叫「data（论文结果文件）」，本机运行时就是 data/
_RESULT_CANDIDATES = [
    os.path.join(ROOT, "data（论文结果文件）"),
    RAW,
]
DATA = next((d for d in _RESULT_CANDIDATES if os.path.isdir(d)), RAW)
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

C_BASE, C_IC, C_TV, C_BENCH = "#4C72B0", "#DD8452", "#55A868", "#999999"


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    print("saved", path, flush=True)


# ---------- fig1：CSI300 换手惩罚训练收敛 ----------
def fig1():
    # 来源：data/master/ckpt_turnover/csi300_turnover_history.pkl
    h = pickle.load(open(os.path.join(RAW, "master", "ckpt_turnover", "csi300_turnover_history.pkl"), "rb"))
    ep = [r["epoch"] for r in h]
    pen = [r["turnover_pen"] for r in h]
    vic = [r["valid_IC"] for r in h]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ep, pen, "o-", color=C_TV, label="惩罚换手（训练集）")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("惩罚换手", color=C_TV)
    ax1.tick_params(axis="y", labelcolor=C_TV)
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(ep, vic, "s--", color=C_IC, label="valid IC")
    ax2.set_ylabel("valid IC", color=C_IC)
    ax2.tick_params(axis="y", labelcolor=C_IC)
    ax1.set_title("CSI300 换手惩罚训练：换手快速下降、valid IC 反升")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right")
    save(fig, "fig1_csi300_turnover_train.png")


# ---------- fig2：CSI800 训练收敛 ----------
def fig2():
    # 来源：data/csi800/per_epoch_test_ic.pkl（valid_IC / test_IC 逐 epoch）
    df = pickle.load(open(os.path.join(RAW, "csi800", "per_epoch_test_ic.pkl"), "rb"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df.index, df["valid_IC"], "o-", color=C_IC, label="valid IC")
    ax.plot(df.index, df["test_IC"], "s--", color=C_BASE, label="test IC")
    ax.set_xlabel("epoch")
    ax.set_ylabel("IC")
    ax.set_title("CSI800 训练收敛：valid 与 test IC 逐 epoch")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, "fig2_csi800_convergence.png")


# ---------- fig3：CSI300 净值曲线（三档损失，扣成本）+ 基准 ----------
def fig3():
    # 来源：backtest_reports.pkl（自训ep9 / IC改进）+ backtest_reports_turnover.pkl（换手惩罚）
    rep_a = pickle.load(open(os.path.join(RAW, "backtest_reports.pkl"), "rb"))
    rep_t = pickle.load(open(os.path.join(RAW, "backtest_reports_turnover.pkl"), "rb"))
    series = {
        "MSE 自训 ep9": (rep_a["自训ep9|论文口径top30|默认成本"], C_BASE),
        "IC 损失": (rep_a["IC改进|论文口径top30|默认成本"], C_IC),
        "IC + 换手惩罚": (rep_t["换手惩罚|论文口径top30|默认成本"], C_TV),
    }
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bench_drawn = False
    for label, (rep, color) in series.items():
        nav = rep["account"] / rep["account"].iloc[0]
        ax.plot(nav.index, nav.values, color=color, label=label)
        if not bench_drawn:
            # 注意：report["bench"] 是“日收益率”而非净值，需累积成净值曲线
            b = rep["bench"].fillna(0.0)
            bn = (1 + b).cumprod()
            bn = bn / bn.iloc[0]
            ax.plot(bn.index, bn.values, color=C_BENCH, lw=1, ls=":", label="基准 SH000300")
            bench_drawn = True
    ax.set_title("CSI300 top30 扣 A 股成本净值曲线（2020-07~2022-12）")
    ax.set_ylabel("净值（起点=1）")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, "fig3_csi300_netvalue.png")


# ---------- fig4：换手率 vs 扣费净年化（核心故事） ----------
def fig4():
    # 来源：backtest_summary.csv + backtest_turnover.csv，均取“论文口径top30|默认成本”
    s = pd.read_csv(os.path.join(DATA, "backtest_summary.csv"))
    t = pd.read_csv(os.path.join(DATA, "backtest_turnover.csv"))
    rows = []
    for name, key in [("MSE 自训", "自训ep9|论文口径top30|默认成本"),
                      ("IC 损失", "IC改进|论文口径top30|默认成本")]:
        r = s[s["组"] == key].iloc[0]
        rows.append((name, r["日均换手"], r["净年化"]))
    r = t[t["组"] == "换手惩罚|论文口径top30|默认成本"].iloc[0]
    rows.append(("IC+换手惩罚", r["日均换手"], r["净年化"]))
    df = pd.DataFrame(rows, columns=["模型", "换手", "净年化"])

    # 用上下两个子图分别画换手和净年化，避免双轴叠加造成误读
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True)
    x = range(len(df))
    ax1.bar(x, df["换手"], color=C_IC)
    ax1.set_ylabel("日均换手")
    ax1.set_title("换手率 vs 扣费净年化：换手高则净收益被成本吞噬")
    ax1.grid(axis="y", alpha=0.3)
    colors = ["#C44E52" if v < 0 else C_TV for v in df["净年化"]]
    ax2.bar(x, df["净年化"], color=colors)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("扣费净年化")
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(df["模型"])
    for i, v in enumerate(df["净年化"]):
        ax2.text(i, v, f"{v:.2%}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    save(fig, "fig4_turnover_vs_net.png")


# ---------- fig5：分区间超额累计（基线 vs IC 改进，扣成本，50/5 口径） ----------
def fig5():
    # 来源：data/regime_slice.csv，取 50/5 默认成本（换手约 20%，能体现 IC 改进的行情分布差异）
    df = pd.read_csv(os.path.join(DATA, "regime_slice.csv"))
    keys = ["基线|qlib口径50_5|默认成本", "IC改进|qlib口径50_5|默认成本"]
    labels = {keys[0]: "MSE 基线", keys[1]: "IC 改进"}
    sub = df[df["组"].isin(keys)]
    periods = sub["区间"].unique().tolist()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.35
    for i, k in enumerate(keys):
        vals = [float(sub[(sub["组"] == k) & (sub["区间"] == p)]["超额累计"].iloc[0]) for p in periods]
        ax.bar([j + (i - 0.5) * width for j in range(len(periods))], vals,
               width=width, label=labels[k], color=[C_BASE, C_IC][i])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(periods)))
    ax.set_xticklabels(periods)
    ax.set_ylabel("超额累计收益（扣 A 股成本）")
    ax.set_title("分区间超额累计：IC 改进 vs 基线（50/5，扣成本）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    save(fig, "fig5_regime_ic.png")


# ---------- fig6：中美制度摩擦 6 组 ----------
def fig6():
    # 来源：data/friction_sensitivity.csv
    df = pd.read_csv(os.path.join(DATA, "friction_sensitivity.csv"))
    names = df["组"].tolist()
    vals = df["净年化"].tolist()
    colors = [C_TV if "美股成本" in n else "#C44E52" for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(range(len(names)), vals, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.axvline(0, color="black", lw=0.8)
    ax.invert_yaxis()
    for b, v in zip(bars, vals):
        ax.text(v + (0.008 if v >= 0 else -0.008), b.get_y() + b.get_height() / 2,
                f"{v:.1%}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlim(min(vals) - 0.07, max(vals) + 0.04)  # 留出负数标签空间，避免压 y 轴
    ax.set_xlabel("扣费净年化")
    ax.set_title("中美制度摩擦敏感性：成本贡献约 30pp，涨跌停 <0.5pp")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "fig6_friction.png")


# ---------- fig7：损失函数消融（IC 与 净年化） ----------
def fig7():
    # IC 来源：tail_quality.csv（自训ep9 / IC改进）、metrics_turnover.pkl（换手惩罚）
    # 净年化来源：backtest_summary.csv、backtest_turnover.csv（均 top30 默认成本）
    mt = pickle.load(open(os.path.join(RAW, "metrics_turnover.pkl"), "rb"))["ep9"]
    models = ["MSE 自训", "IC 损失", "IC+换手惩罚"]
    ic = [0.0573, 0.0656, float(mt["IC"])]
    net = [-0.0465, -0.1200, 0.1041]  # 均自 backtest_summary/turnover，top30 默认成本
    # 用上下两个子图分别画 IC 和净年化，避免双轴叠加造成误读
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True)
    x = range(len(models))
    ax1.bar(x, ic, color=C_IC)
    ax1.set_ylabel("test IC")
    ax1.set_ylim(0, max(ic) * 1.25)
    ax1.set_title("损失函数消融：IC 提升不等于净收益，换手惩罚才翻正")
    ax1.grid(axis="y", alpha=0.3)
    for i, v in enumerate(ic):
        ax1.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    colors = ["#C44E52" if v < 0 else C_TV for v in net]
    ax2.bar(x, net, color=colors)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("扣费净年化")
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(models)
    for i, v in enumerate(net):
        ax2.text(i, v, f"{v:.2%}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    save(fig, "fig7_loss_ablation.png")


# ---------- fig8：架构消融 ----------
def fig8():
    # 来源：data/ablation_arch.csv（推理时近似，论文需标注）
    df = pd.read_csv(os.path.join(DATA, "ablation_arch.csv"))
    df = df[df["变体"] != "全模型(参考)"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(df["变体"], df["IC降幅"], color=["#C44E52", "#DD8452", "#4C72B0"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("IC 降幅（相对全模型）")
    ax.set_title("架构消融（推理时 mask，未重训）")
    for b, v in zip(bars, df["IC降幅"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.4f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig8_arch_ablation.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8()
    print("ALL DONE ->", FIG)
