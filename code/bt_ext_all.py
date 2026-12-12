# -*- coding: utf-8 -*-
"""
bt_ext_all.py —— 新版回测调度器（逐组独立子进程，避免 Qlib 连续回测崩溃）

与旧 bt_all.py 的区别：
    1) 回测区间、基准、成本档位都可按实验阶段配置；
    2) 成本区分「A股旧费率 0.25% 卖出」和「印花税减半后 0.20%」；
    3) 预测文件不存在时自动跳过，方便分阶段推进。

用法：
    python code/bt_ext_all.py --stage frozen_csi300
    python code/bt_ext_all.py --stage frozen_csi800
    python code/bt_ext_all.py --stage retrain_csi300

输出：
    data/ext/bt_{stage}.csv          汇总表（每组一行）
    data/ext/bt_{stage}_reports.pkl  每组的完整日报表（画净值曲线用）
"""
import argparse
import os
import pickle
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "ext")
PARTS = os.path.join(ROOT, ".tmp", "bt_ext_parts")
PY = sys.executable
WORKER = os.path.join(ROOT, "code", "bt_one_ext.py")

# 每个阶段：回测区间 + 基准 + 作业列表
STAGES = {
    # 旧模型（2020 年前权重）外推到 2023-2026：检验模型是否衰减
    "frozen_csi300": {
        "bench": "SH000300", "start": "2023-01-03", "end": "2026-09-16",
        "jobs": [
            ("pred_csi300_frozen_mse", "冻结MSE|top30|旧费率", 30, 30, 1),
            ("pred_csi300_frozen_mse", "冻结MSE|top30|新费率", 30, 30, 3),
            ("pred_csi300_frozen_mse", "冻结MSE|50_5|新费率", 50, 5, 3),
            ("pred_csi300_frozen_ic", "冻结IC|top30|旧费率", 30, 30, 1),
            ("pred_csi300_frozen_ic", "冻结IC|top30|新费率", 30, 30, 3),
            ("pred_csi300_frozen_ic", "冻结IC|50_5|新费率", 50, 5, 3),
        ],
    },
    "frozen_csi800": {
        "bench": "SH000906", "start": "2023-01-03", "end": "2026-09-16",
        "jobs": [
            ("pred_csi800_frozen_mse", "冻结MSE|top30|旧费率", 30, 30, 1),
            ("pred_csi800_frozen_mse", "冻结MSE|top30|新费率", 30, 30, 3),
            ("pred_csi800_frozen_mse", "冻结MSE|50_5|新费率", 50, 5, 3),
        ],
    },
    # 最新重训：2024-07 ~ 2026-09 样本外
    "retrain_csi300": {
        "bench": "SH000300", "start": "2024-07-01", "end": "2026-09-16",
        "jobs": [
            ("pred_csi300_retrain_mse", "重训MSE|top30|旧费率", 30, 30, 1),
            ("pred_csi300_retrain_mse", "重训MSE|top30|新费率", 30, 30, 3),
            ("pred_csi300_retrain_mse", "重训MSE|50_5|新费率", 50, 5, 3),
            ("pred_csi300_retrain_ic", "重训IC|top30|新费率", 30, 30, 3),
            ("pred_csi300_retrain_ic", "重训IC|50_5|新费率", 50, 5, 3),
            ("pred_csi300_retrain_tail", "重训尾部|top30|新费率", 30, 30, 3),
            ("pred_csi300_retrain_tail", "重训尾部|50_5|新费率", 50, 5, 3),
            ("pred_csi300_retrain_h20", "重训20日|top30|新费率", 30, 30, 3),
            ("pred_csi300_retrain_h20", "重训20日|50_5|新费率", 50, 5, 3),
            ("pred_csi300_retrain_nogate", "消融无门控|top30|新费率", 30, 30, 3),
            ("pred_csi300_retrain_nogate", "消融无门控|50_5|新费率", 50, 5, 3),
        ],
    },
    "retrain_csi800": {
        "bench": "SH000906", "start": "2024-07-01", "end": "2026-09-16",
        "jobs": [
            ("pred_csi800_retrain_mse", "重训MSE|top30|旧费率", 30, 30, 1),
            ("pred_csi800_retrain_mse", "重训MSE|top30|新费率", 30, 30, 3),
            ("pred_csi800_retrain_mse", "重训MSE|50_5|新费率", 50, 5, 3),
        ],
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    a = ap.parse_args()
    cfg = STAGES[a.stage]

    os.makedirs(PARTS, exist_ok=True)
    rows, reports, skipped = [], {}, []
    for pred, name, topk, ndrop, cost in cfg["jobs"]:
        pred_path = os.path.join(EXT, f"{pred}.pkl")
        if not os.path.exists(pred_path):
            skipped.append(name)
            continue
        out = os.path.join(PARTS, f"{a.stage}_{len(rows)}.pkl")
        cmd = [PY, WORKER, "--pred", pred_path,
               "--topk", str(topk), "--ndrop", str(ndrop), "--cost", str(cost),
               "--limit", "0.095", "--bench", cfg["bench"],
               "--start", cfg["start"], "--end", cfg["end"],
               "--name", name, "--out", out]
        print("RUN", name, flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout.strip(), flush=True)
        if r.returncode != 0:
            print("FAILED", name, "|", r.stderr.strip()[-500:], flush=True)
            continue
        obj = pickle.load(open(out, "rb"))
        rows.append(obj["row"])
        reports[name] = obj["report"]

    if not rows:
        print(f"没有可回测的组（跳过 {len(skipped)} 组）")
        return

    df = pd.DataFrame(rows).set_index("组")
    df.to_csv(os.path.join(EXT, f"bt_{a.stage}.csv"), encoding="utf-8-sig")
    pickle.dump(reports, open(os.path.join(EXT, f"bt_{a.stage}_reports.pkl"), "wb"))
    print(f"\n===== {a.stage} =====")
    print(df.to_string())
    if skipped:
        print(f"跳过 {len(skipped)} 组（预测文件未生成）：{skipped}")


if __name__ == "__main__":
    main()
