# -*- coding: utf-8 -*-
"""
bt_one.py —— 单组回测 worker（每次一个独立进程）

为什么要拆进程：
    同一进程里连续调用多次 qlib.backtest 会触发 0xC0000005（状态累积），
    但单组全区间（611 天）只需约 40 秒且稳定。
    因此由 bt_all.py 逐组 subprocess 调用本脚本，一组一个进程。

用法（一般由 bt_all.py 调用）：
    python bt_one.py --pred <pkl> --topk 30 --ndrop 30 --cost 1 \
                     --limit 0.095 --bench SH000300 --name "..." --out part.pkl
"""
import os
import argparse
import pickle

import torch  # noqa: F401,E402 必须先 import torch
import qlib  # noqa: E402
import pandas as pd  # noqa: E402
from qlib.constant import REG_CN  # noqa: E402
from qlib.backtest import backtest  # noqa: E402
from qlib.contrib.evaluate import risk_analysis  # noqa: E402
from qlib.contrib.strategy import TopkDropoutStrategy  # noqa: F401,E402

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


START, END = "2020-07-01", "2022-12-30"

# 成本档位：0=零成本，1=A股（0.15%/0.25% + 5 元最低佣金），2=美股（0.02%/0.02%，无最低）
COST_TABLE = {0: (0.0, 0.0, 0), 1: (0.0015, 0.0025, 5), 2: (0.0002, 0.0002, 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--topk", type=int, required=True)
    ap.add_argument("--ndrop", type=int, required=True)
    ap.add_argument("--cost", type=int, required=True)
    ap.add_argument("--limit", type=float, required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    qlib.init(provider_uri=os.environ.get("QLIB_DIR") or _default_qlib_dir(),
              region=REG_CN, kernels=1)
    sig = pd.read_pickle(a.pred)
    codes = sorted(set(sig.index.get_level_values("instrument")))
    print(f"[{a.name}] 信号 {sig.shape}，股票池 {len(codes)}", flush=True)

    strategy = {"class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy",
                "kwargs": {"signal": sig, "topk": a.topk, "n_drop": a.ndrop,
                           "only_tradable": True}}
    executor = {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}
    oc, cc, mc = COST_TABLE[a.cost]
    ex = {"freq": "day", "codes": codes, "deal_price": ("$close", "$close"),
          "limit_threshold": a.limit,
          "open_cost": oc, "close_cost": cc,
          "min_cost": mc, "trade_unit": 100}

    pm, _ = backtest(start_time=START, end_time=END, strategy=strategy, executor=executor,
                     benchmark=a.bench, account=1e8, exchange_kwargs=ex)
    rep = pm["1day"][0]

    net = rep["account"].pct_change().fillna(0.0)
    ana = risk_analysis(net - rep["bench"], freq="day")
    row = {"组": a.name,
           "净年化": float((1 + net).prod() ** (252 / len(net)) - 1),
           "超额年化AR": float(ana.loc["annualized_return", "risk"]),
           "IR": float(ana.loc["information_ratio", "risk"]),
           "超额最大回撤": float(ana.loc["max_drawdown", "risk"]),
           "日均换手": float(rep["turnover"].iloc[1:].mean()),
           "期末净值": float(rep["account"].iloc[-1] / rep["account"].iloc[0])}
    print(f"[{a.name}] 净年化 {row['净年化']:.2%} 超额 {row['超额年化AR']:.2%} "
          f"IR {row['IR']:.2f} 换手 {row['日均换手']:.2%}", flush=True)

    with open(a.out, "wb") as f:
        pickle.dump({"row": row, "report": rep}, f)


if __name__ == "__main__":
    main()
