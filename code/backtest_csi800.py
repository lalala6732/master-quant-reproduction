# -*- coding: utf-8 -*-
"""
backtest_csi800.py —— CSI800 预测信号的 Qlib 回测（4 组）

口径与 CSI300 的 29 组完全一致：
    区间 2020-07-01~2022-12-30，1 亿初始资金，收盘价成交，涨跌停 0.095，
    费率 0.15%/0.25%，最低佣金 5 元，1 手 100 股；基准用 SH000906（中证800）。

产物：
    data/csi800/backtest_csi800.csv
    data/csi800/backtest_reports_csi800.pkl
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
OUT = os.path.join(ROOT, "data", "csi800")

import torch  # noqa: F401,E402  必须先 import torch（qlib 原生库顺序坑）
import qlib  # noqa: E402
from qlib.constant import REG_CN  # noqa: E402
from qlib.backtest import backtest  # noqa: E402
from qlib.contrib.evaluate import risk_analysis  # noqa: E402
from qlib.contrib.strategy import TopkDropoutStrategy  # noqa: F401,E402

START, END = "2020-07-01", "2022-12-30"
OPEN_COST, CLOSE_COST = 0.0015, 0.0025
LIMIT_THRESHOLD = 0.095
INIT_CASH = 1e8
BENCH = "SH000906"          # 中证800


def run(signal, codes, topk, n_drop, cost_on):
    strategy = {"class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy",
                "kwargs": {"signal": signal, "topk": topk, "n_drop": n_drop,
                           "only_tradable": True}}
    executor = {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}
    ex = {"freq": "day", "codes": codes, "deal_price": ("$close", "$close"),
          "limit_threshold": LIMIT_THRESHOLD,
          "open_cost": OPEN_COST if cost_on else 0.0,
          "close_cost": CLOSE_COST if cost_on else 0.0,
          "min_cost": 5 if cost_on else 0, "trade_unit": 100}
    pm, _ = backtest(start_time=START, end_time=END, strategy=strategy, executor=executor,
                     benchmark=BENCH, account=INIT_CASH, exchange_kwargs=ex)
    return pm["1day"][0]


def evaluate(rep, name):
    acc = rep["account"]
    net = acc.pct_change().fillna(0.0)
    ana = risk_analysis(net - rep["bench"], freq="day")
    return {"组": name,
            "净年化": (1 + net).prod() ** (252 / len(net)) - 1,
            "超额年化AR": ana.loc["annualized_return", "risk"],
            "IR": ana.loc["information_ratio", "risk"],
            "超额最大回撤": ana.loc["max_drawdown", "risk"],
            "日均换手": rep["turnover"].iloc[1:].mean(),
            "期末净值": acc.iloc[-1] / acc.iloc[0]}


def main():
    qlib.init(provider_uri=os.environ.get("QLIB_DIR") or _default_qlib_dir(),
              region=REG_CN, kernels=1)

    # ep9 已是 valid IC 最优轮（0.0643），两者同一模型，只跑一套
    variants = [("ep9", "pred_csi800.pkl")]
    groups = [("论文口径top30", 30, 30), ("qlib口径50_5", 50, 5)]

    reports, rows = {}, []
    for tag, fn in variants:
        path = os.path.join(OUT, fn)
        if not os.path.exists(path):
            print(f"{fn} 不存在，跳过", flush=True)
            continue
        sig = pd.read_pickle(path)
        codes = sorted(set(sig.index.get_level_values("instrument")))
        print(f"\n=== {tag}: 信号 {sig.shape}，股票池 {len(codes)} 只 ===", flush=True)
        for gname, k, d in groups:
            for cost_on in (False, True):
                name = f"CSI800-{tag}|{gname}|{'默认成本' if cost_on else '零成本'}"
                print(f"回测 {name} ...", flush=True)
                rep = run(sig, codes, k, d, cost_on)
                reports[name] = rep
                r = evaluate(rep, name)
                rows.append(r)
                print(f"  净年化 {r['净年化']:.2%} 超额 {r['超额年化AR']:.2%} "
                      f"IR {r['IR']:.2f} 换手 {r['日均换手']:.2%}", flush=True)

    pd.DataFrame(rows).set_index("组").to_csv(os.path.join(OUT, "backtest_csi800.csv"),
                                              encoding="utf-8-sig")
    pickle.dump(reports, open(os.path.join(OUT, "backtest_reports_csi800.pkl"), "wb"))
    print("\n已保存 backtest_csi800.csv / backtest_reports_csi800.pkl", flush=True)


if __name__ == "__main__":
    main()
