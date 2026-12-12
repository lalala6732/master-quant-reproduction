# -*- coding: utf-8 -*-
"""
predict_csi800_all.py —— CSI800 全部 10 个 epoch 的测试集评估

为什么评全部轮次：
    训练日志显示 valid IC 从 ep0 的 0.0616 一路降到 ep8 的 0.0205（过拟合）。
    只按论文"固定第 10 轮"取模型会拿到一个偏差的数字；
    这里同时给出 ep9（论文协议）与 best-valid（验证集最优）两套结果。

产物：
    data/csi800/per_epoch_test_ic.pkl      10 行 × (test_IC/ICIR/RIC/RICIR + valid_IC)
    data/csi800/pred_csi800.pkl            ep9 预测（论文协议）
    data/csi800/pred_csi800_best.pkl       best-valid 预测
    data/csi800/metrics_csi800.pkl         {'ep9': {...}, 'best_valid': {...}, 'best_epoch': int}
"""
import os
import pickle
import sys
import time

import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "MASTER-master"))
sys.path.insert(0, os.path.join(ROOT, "code"))
from master import MASTERModel  # noqa: E402

OUT = os.path.join(ROOT, "data", "csi800")


def build_model():
    return MASTERModel(
        d_feat=158, d_model=256, t_nhead=4, s_nhead=2,
        T_dropout_rate=0.5, S_dropout_rate=0.5,
        beta=2, gate_input_start_index=158, gate_input_end_index=221,
        n_epochs=10, lr=1e-5, GPU=0, seed=0, train_stop_loss_thred=0.95,
        save_path=os.path.join(OUT, "ckpt"), save_prefix="csi800",
    )


def main():
    with open(os.path.join(OUT, "master", "csi800_dl_test.pkl"), "rb") as f:
        dl_test = pickle.load(f)
    print("test 样本:", len(dl_test), flush=True)

    # 训练日志里的 valid 指标，用来挑 best-valid 轮次
    history = pickle.load(open(os.path.join(OUT, "train_history.pkl"), "rb"))
    valid_ic = {h["epoch"]: h["valid_IC"] for h in history}

    preds, rows = {}, []
    for ep in range(10):
        path = os.path.join(OUT, "ckpt", f"csi800_ep{ep}.pkl")
        if not os.path.exists(path):
            print(f"ep{ep} 无 checkpoint，跳过", flush=True)
            continue
        t0 = time.time()
        model = build_model()
        model.model.load_state_dict(torch.load(path, map_location=model.device))
        model.fitted = ep
        pred, metrics = model.predict(dl_test)
        preds[ep] = pred
        rows.append({"epoch": ep, "valid_IC": valid_ic.get(ep),
                     "test_IC": metrics["IC"], "test_ICIR": metrics["ICIR"],
                     "test_RIC": metrics["RIC"], "test_RICIR": metrics["RICIR"]})
        print(f"ep{ep}: test IC {metrics['IC']:.4f} ICIR {metrics['ICIR']:.3f} "
              f"RIC {metrics['RIC']:.4f} | {(time.time()-t0)/60:.1f} 分钟", flush=True)
        del model

    df = pd.DataFrame(rows).set_index("epoch")
    df.to_pickle(os.path.join(OUT, "per_epoch_test_ic.pkl"))
    print("\n逐 epoch 测试集指标:\n", df.round(4), flush=True)

    # 论文协议：固定第 10 轮
    preds[9].to_pickle(os.path.join(OUT, "pred_csi800.pkl"))
    # 验证集最优轮
    best_ep = max(valid_ic, key=valid_ic.get)
    preds[best_ep].to_pickle(os.path.join(OUT, "pred_csi800_best.pkl"))

    met = {"ep9": {k: float(v) for k, v in
                   zip(["IC", "ICIR", "RIC", "RICIR"],
                       df.loc[9, ["test_IC", "test_ICIR", "test_RIC", "test_RICIR"]])},
           "best_valid": {k: float(v) for k, v in
                          zip(["IC", "ICIR", "RIC", "RICIR"],
                              df.loc[best_ep, ["test_IC", "test_ICIR", "test_RIC", "test_RICIR"]])},
           "best_epoch": int(best_ep)}
    pickle.dump(met, open(os.path.join(OUT, "metrics_csi800.pkl"), "wb"))
    print(f"\nbest-valid 轮次 = ep{best_ep}", flush=True)
    print("指标汇总:", met, flush=True)


if __name__ == "__main__":
    main()
