# -*- coding: utf-8 -*-
"""
predict_csi800.py —— 用训练好的 CSI800 模型在测试集上预测并输出指标

产物：
    data/csi800/pred_csi800.pkl      测试集预测 Series（MultiIndex: instrument, datetime）
    data/csi800/metrics_csi800.pkl   {'IC','ICIR','RIC','RICIR'}
"""
import os
import pickle
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "MASTER-master"))
sys.path.insert(0, os.path.join(ROOT, "code"))
from master import MASTERModel  # noqa: E402

OUT = os.path.join(ROOT, "data", "csi800")


def main(epoch=9):
    with open(os.path.join(OUT, "master", "csi800_dl_test.pkl"), "rb") as f:
        dl_test = pickle.load(f)
    print("test 样本:", len(dl_test), flush=True)

    model = MASTERModel(
        d_feat=158, d_model=256, t_nhead=4, s_nhead=2,
        T_dropout_rate=0.5, S_dropout_rate=0.5,
        beta=2, gate_input_start_index=158, gate_input_end_index=221,
        n_epochs=10, lr=1e-5, GPU=0, seed=0, train_stop_loss_thred=0.95,
        save_path=os.path.join(OUT, "ckpt"), save_prefix="csi800",
    )
    model.model.load_state_dict(torch.load(os.path.join(OUT, "ckpt", f"csi800_ep{epoch}.pkl"),
                                           map_location=model.device))
    model.fitted = epoch

    pred, metrics = model.predict(dl_test)
    pred.to_pickle(os.path.join(OUT, "pred_csi800.pkl"))
    pickle.dump(metrics, open(os.path.join(OUT, "metrics_csi800.pkl"), "wb"))
    print("metrics:", {k: round(float(v), 4) for k, v in metrics.items()}, flush=True)
    print("预测条数:", len(pred), flush=True)


if __name__ == "__main__":
    main()
