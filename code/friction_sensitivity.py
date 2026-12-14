# -*- coding: utf-8 -*-
"""
friction_sensitivity.py —— 中美制度摩擦敏感性实验（评分标准 70-80 档第 4 条）

要回答的问题
    「中美市场制度差异对模型有效性的影响有多大？」
    我们不空谈，直接把两个最能量化的制度差异做成网格：
      ① 涨跌停：A 股 ±10% vs A 股创业板 ±20% vs 接近无限制(±50%)
      ② 交易成本：A 股 0.15%/0.25% + 5 元最低佣金 vs 美股 0.02%/0.02% 无最低佣金

    3 × 2 = 6 组，用同一份 CSI300 预测（自训 ep9）跑 Qlib 回测。
    差额即为「制度摩擦」对净收益的贡献。

无法模拟的部分（论文需如实说明）
    T+1 vs T+0、融券做空限制、停牌制度 —— 日频回测无法还原，只能定性讨论。

输入：data/pred_master.pkl（自训 ep9 预测，182598 条）
输出：data/friction_sensitivity.csv、data/friction_reports.pkl
"""
import os
import pickle
import sys

import pandas as pd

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
sys.path.insert(0, os.path.join(ROOT, "code", "MASTER-master"))
DATA = os.path.join(ROOT, "data")

import torch  # noqa: F401,E402 必须先 import torch
import qlib  # noqa: E402
from qlib.constant import REG_CN  # noqa: E402
from qlib.backtest import backtest  # noqa: E402
from qlib.contrib.evaluate import risk_analysis  # noqa: E402
from qlib.contrib.strategy import TopkDropoutStrategy  # noqa: F401,E402

START, END = "2020-07-01", "2022-12-30"
BENCH = "SH000300"

# 涨跌停档位：0.50 近似「无限制」（qlib 传 None 也能跑，但用数值更稳）
LIMITS = [(0.095, "A股±10%"), (0.20, "创业板±20%"), (0.50, "近似无限制")]
# 成本档位：(开仓, 平仓, 最低佣金, 名称)
COSTS = [(0.0015, 0.0025, 5, "A股成本"), (0.0002, 0.0002, 0, "美股成本")]


def run(sig, codes, limit, cost):
    open_cost, close_cost, min_cost, _ = cost
    strategy = {"class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy",
                "kwargs": {"signal": sig, "topk": 30, "n_drop": 30, "only_tradable": True}}
    executor = {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}
    ex = {"freq": "day", "codes": codes, "deal_price": ("$close", "$close"),
          "limit_threshold": limit,
          "open_cost": open_cost, "close_cost": close_cost,
          "min_cost": min_cost, "trade_unit": 100}
    pm, _ = backtest(start_time=START, end_time=END, strategy=strategy, executor=executor,
                     benchmark=BENCH, account=1e8, exchange_kwargs=ex)
    return pm["1day"][0]


def evaluate(rep, name):
    net = rep["account"].pct_change().fillna(0.0)
    ana = risk_analysis(net - rep["bench"], freq="day")
    return {"组": name,
            "净年化": (1 + net).prod() ** (252 / len(net)) - 1,
            "超额年化AR": ana.loc["annualized_return", "risk"],
            "IR": ana.loc["information_ratio", "risk"],
            "超额最大回撤": ana.loc["max_drawdown", "risk"],
            "日均换手": rep["turnover"].iloc[1:].mean(),
            "期末净值": rep["account"].iloc[-1] / rep["account"].iloc[0]}


def main():
    qlib.init(provider_uri=os.environ.get("QLIB_DIR") or _default_qlib_dir(),
              region=REG_CN, kernels=1)
    sig = pd.read_pickle(os.path.join(DATA, "pred_master.pkl"))
    codes = sorted(set(sig.index.get_level_values("instrument")))
    print(f"信号 {sig.shape}，股票池 {len(codes)} 只", flush=True)

    reports, rows = {}, []
    for lim, lim_name in LIMITS:
        for cost in COSTS:
            name = f"{lim_name}+{cost[3]}"
            print("回测", name, "...", flush=True)
            rep = run(sig, codes, lim, cost)
            reports[name] = rep
            r = evaluate(rep, name)
            rows.append(r)
            print(f"  净年化 {r['净年化']:.2%} | 超额 {r['超额年化AR']:.2%} | "
                  f"IR {r['IR']:.2f} | 换手 {r['日均换手']:.2%}", flush=True)

    df = pd.DataFrame(rows).set_index("组")
    df.to_csv(os.path.join(DATA, "friction_sensitivity.csv"), encoding="utf-8-sig")
    pickle.dump(reports, open(os.path.join(DATA, "friction_reports.pkl"), "wb"))
    print("\n" + df.to_string(), flush=True)
    print("已保存 friction_sensitivity.csv / friction_reports.pkl", flush=True)


if __name__ == "__main__":
    main()
