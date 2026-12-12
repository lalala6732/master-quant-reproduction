# -*- coding: utf-8 -*-
"""
bt_all.py —— 逐组调用 bt_one.py（每组独立进程），合并结果

覆盖三块：
    1. CSI800 四组（pred_csi800.pkl，基准 SH000906）
    2. 中美制度摩擦六组（pred_master.pkl，基准 SH000300）
    3. 换手惩罚四组（pred_turnover.pkl，存在才跑）

输出：
    data/csi800/backtest_csi800.csv / backtest_reports_csi800.pkl
    data/friction_sensitivity.csv    / friction_reports.pkl
    data/backtest_turnover.csv       / backtest_reports_turnover.pkl
"""
import os
import pickle
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PARTS = os.path.join(ROOT, ".tmp", "bt_parts")
PY = sys.executable
WORKER = os.path.join(ROOT, "code", "bt_one.py")

# 成本档位：0=零成本，1=A股成本，2=美股成本（见 bt_one.COST_TABLE）
FRICTION_JOBS = [
    ("A股±10%+A股成本", 0.095, 1),
    ("A股±10%+美股成本", 0.095, 2),
    ("创业板±20%+A股成本", 0.200, 1),
    ("创业板±20%+美股成本", 0.200, 2),
    ("近似无限制+A股成本", 0.500, 1),
    ("近似无限制+美股成本", 0.500, 2),
]


def run_one(pred, topk, ndrop, cost_code, limit, bench, name, out):
    cmd = [PY, WORKER, "--pred", os.path.join(DATA, pred),
           "--topk", str(topk), "--ndrop", str(ndrop),
           "--cost", str(cost_code), "--limit", str(limit),
           "--bench", bench, "--name", name, "--out", out]
    print("RUN", name, flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print("FAILED", name, "|", r.stderr.strip()[-500:], flush=True)
        return False
    return True


def main():
    os.makedirs(PARTS, exist_ok=True)
    results = {"csi800": [], "friction": [], "turnover": []}

    # ---- CSI800 ----
    jobs8 = [("论文口径top30|零成本", 30, 30, 0), ("论文口径top30|默认成本", 30, 30, 1),
             ("qlib口径50_5|零成本", 50, 5, 0), ("qlib口径50_5|默认成本", 50, 5, 1)]
    for tag, k, d, c in jobs8:
        name = f"CSI800|{tag}"
        out = os.path.join(PARTS, f"c8_{k}_{d}_{c}.pkl")
        if run_one("csi800/pred_csi800.pkl", k, d, c, 0.095, "SH000906", name, out):
            results["csi800"].append(out)

    # ---- 制度摩擦 ----
    for i, (name, lim, cost) in enumerate(FRICTION_JOBS):
        out = os.path.join(PARTS, f"fr_{i}.pkl")
        if run_one("pred_master.pkl", 30, 30, cost, lim, "SH000300", name, out):
            results["friction"].append(out)

    # ---- 换手惩罚（可选）----
    if os.path.exists(os.path.join(DATA, "pred_turnover.pkl")):
        jobst = [("论文口径top30|零成本", 30, 30, 0), ("论文口径top30|默认成本", 30, 30, 1),
                 ("qlib口径50_5|零成本", 50, 5, 0), ("qlib口径50_5|默认成本", 50, 5, 1)]
        for tag, k, d, c in jobst:
            name = f"换手惩罚|{tag}"
            out = os.path.join(PARTS, f"tv_{k}_{d}_{c}.pkl")
            if run_one("pred_turnover.pkl", k, d, c, 0.095, "SH000300", name, out):
                results["turnover"].append(out)
    else:
        print("pred_turnover.pkl 不存在，跳过换手惩罚回测", flush=True)

    # ---- 合并 ----
    targets = {
        "csi800": (os.path.join(DATA, "csi800", "backtest_csi800.csv"),
                   os.path.join(DATA, "csi800", "backtest_reports_csi800.pkl")),
        "friction": (os.path.join(DATA, "friction_sensitivity.csv"),
                     os.path.join(DATA, "friction_reports.pkl")),
        "turnover": (os.path.join(DATA, "backtest_turnover.csv"),
                     os.path.join(DATA, "backtest_reports_turnover.pkl")),
    }
    for key, parts in results.items():
        if not parts:
            continue
        rows, reports = [], {}
        for p in parts:
            obj = pickle.load(open(p, "rb"))
            rows.append(obj["row"])
            reports[obj["row"]["组"]] = obj["report"]
        df = pd.DataFrame(rows).set_index("组")
        csv_path, pkl_path = targets[key]
        df.to_csv(csv_path, encoding="utf-8-sig")
        pickle.dump(reports, open(pkl_path, "wb"))
        print(f"\n===== {key} =====", flush=True)
        print(df.to_string(), flush=True)
        print("saved:", csv_path, flush=True)


if __name__ == "__main__":
    main()
