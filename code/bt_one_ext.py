# -*- coding: utf-8 -*-
"""
bt_one_ext.py —— 新版回测 worker：可指定起止日期 + 新成本档位

与旧 bt_one.py 的差别只有两点，其余（Qlib 回测口径）完全一致：
    1) --start / --end 可配置，用来回测 2023-2026；
    2) 成本表新增两档：
       3 = A股新费率（2023-08-28 印花税减半后：买 0.15% / 卖 0.20%）
       4 = A股新费率 + 冲击成本压力测试（买 0.25% / 卖 0.30%）

为什么更新费率：
    原实验卖出手续费 0.25% = 佣金等 0.15% + 印花税 0.10%。
    2023-08-28 起 A 股证券交易印花税减半（0.10% → 0.05%），
    所以最新年份的正确卖出口径是 0.20%，不能再用 0.25%。

用法（通常由 bt_ext_all.py 调用）：
    python bt_one_ext.py --pred data/ext/pred_xxx.pkl --topk 30 --ndrop 30 \
        --cost 3 --limit 0.095 --bench SH000300 --start 2023-01-03 \
        --end 2026-09-16 --name "..." --out part.pkl
"""
import os
import argparse
import pickle

import torch  # noqa: F401,E402 必须先 import torch，再 import qlib
import qlib  # noqa: E402
import pandas as pd  # noqa: E402
from qlib.constant import REG_CN  # noqa: E402
from qlib.backtest import backtest  # noqa: E402
from qlib.contrib.evaluate import risk_analysis  # noqa: E402
from qlib.contrib.strategy import TopkDropoutStrategy  # noqa: F401,E402

# 0=零成本；1=A股旧费率；2=美股；3=A股新费率（印花税减半后）；4=新费率+冲击压力测试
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


COST_TABLE = {
    0: (0.0, 0.0, 0),
    1: (0.0015, 0.0025, 5),
    2: (0.0002, 0.0002, 0),
    3: (0.0015, 0.0020, 5),
    4: (0.0025, 0.0030, 5),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--topk", type=int, required=True)
    ap.add_argument("--ndrop", type=int, required=True)
    ap.add_argument("--cost", type=int, required=True)
    ap.add_argument("--limit", type=float, required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    qlib.init(provider_uri=os.environ.get("QLIB_DIR") or _default_qlib_dir(),
              region=REG_CN, kernels=1)
    sig = pd.read_pickle(a.pred)
    # 只回测预测里出现过的股票，避免 Exchange 去扫全市场（会慢 10 分钟）
    codes = sorted(set(sig.index.get_level_values("instrument")))
    print(f"[{a.name}] 信号 {sig.shape}，股票池 {len(codes)}", flush=True)

    strategy = {"class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy",
                "kwargs": {"signal": sig, "topk": a.topk, "n_drop": a.ndrop,
                           "only_tradable": True}}
    executor = {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}
    oc, cc, mc = COST_TABLE[a.cost]
    ex = {"freq": "day", "codes": codes, "deal_price": ("$close", "$close"),
          "limit_threshold": a.limit, "open_cost": oc, "close_cost": cc,
          "min_cost": mc, "trade_unit": 100}

    pm, _ = backtest(start_time=a.start, end_time=a.end, strategy=strategy,
                     executor=executor, benchmark=a.bench, account=1e8,
                     exchange_kwargs=ex)
    rep = pm["1day"][0]

    # 净收益必须用 account（已扣成本）；report['return'] 是扣成本前的毛收益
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
