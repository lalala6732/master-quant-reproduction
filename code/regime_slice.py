# -*- coding: utf-8 -*-
"""
regime_slice.py —— 分行情切片分析（改进 B，不需要重新训练）

用已有的 29 组回测日频报告，把 2020-07~2022-12 切成三段行情：
    2020H2（疫情后修复）、2021（结构性牛市）、2022（熊市）
看同一个信号在不同市场状态下的表现差异，回应选题报告的 RQ4（模型何时失效）。

输入：data/backtest_reports.pkl（每组含 return/bench/turnover/cost/account 日频序列）
输出：data/regime_slice.csv + 控制台表格
"""
import os
import pickle

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

# 三段行情（测试集覆盖范围内）
PERIODS = [("2020H2 疫情后修复", "2020-07-01", "2020-12-31"),
           ("2021 结构牛", "2021-01-01", "2021-12-31"),
           ("2022 熊市", "2022-01-01", "2022-12-31")]

# 重点组：基线 / 自训ep9 / IC改进 的 top30（零成本+扣成本）与 50/5 扣成本
GROUPS = [
    "基线|论文口径top30|零成本", "基线|论文口径top30|默认成本",
    "自训ep9|论文口径top30|零成本", "自训ep9|论文口径top30|默认成本",
    "IC改进|论文口径top30|零成本", "IC改进|论文口径top30|默认成本",
    "基线|qlib口径50_5|默认成本", "自训ep9|qlib口径50_5|默认成本",
    "IC改进|qlib口径50_5|默认成本",
    "IC改进|top30_n_drop=5|默认成本",   # 降换手组：检验降换手是否在熊市更抗跌
]


def max_drawdown(cum):
    """累计收益序列的最大回撤（负数）。"""
    peak = cum.cummax()
    return float((cum - peak).min())


def main():
    reports = pickle.load(open(os.path.join(DATA, "backtest_reports.pkl"), "rb"))
    rows = []
    for g in GROUPS:
        if g not in reports:
            print(f"[warn] 报告中没有这一组：{g}")
            continue
        rep = reports[g]
        # 用账户净值算日收益（含交易成本），与 29 组汇总口径一致。
        # 注意：rep["return"] 是不含成本的收益，直接用它会让零成本/扣成本两组几乎一样。
        net_full = rep["account"].pct_change().fillna(0.0)
        for pname, s, e in PERIODS:
            sub = rep.loc[s:e]
            if len(sub) == 0:
                continue
            strat = net_full.loc[s:e]      # 策略日收益（含成本）
            bench = sub["bench"]           # 基准日收益
            ex = strat - bench             # 超额日收益
            rows.append({
                "组": g, "区间": pname, "交易日": len(sub),
                "策略累计": float((1 + strat).prod() - 1),
                "基准累计": float((1 + bench).prod() - 1),
                "超额累计": float((1 + strat).prod() - (1 + bench).prod()),
                "IR": float(ex.mean() / (ex.std(ddof=0) + 1e-12) * np.sqrt(252)),
                "超额最大回撤": max_drawdown(ex.cumsum()),
                "日均换手": float(sub["turnover"].iloc[1:].mean()),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA, "regime_slice.csv"), index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 100)
    show = df.copy()
    for c in ["策略累计", "基准累计", "超额累计", "超额最大回撤", "日均换手"]:
        show[c] = (show[c] * 100).round(2)
    show["IR"] = show["IR"].round(2)
    print(show.to_string(index=False))
    print("\n已保存:", os.path.join(DATA, "regime_slice.csv"))


if __name__ == "__main__":
    main()
