# -*- coding: utf-8 -*-
"""
train_csi800.py —— 在 CSI800 上训练 MASTER 基线（复现论文 Table 1 的 CSI800 部分）

要点：
    1. 官方 fit() 只在 train_loss<=0.95 时存盘，实际从未触发 → 这里自己写训练循环，
       每 epoch 存 checkpoint，断了可续跑。
    2. 超参与论文/CSI300 完全一致：d_model=256, t_nhead=4, s_nhead=2, dropout=0.5,
       lr=1e-5, 10 epoch, seed=0；唯一区别是 beta=2（论文对 CSI800 用 2）。
    3. 每轮在 valid 上算 IC/ICIR/RIC/RICIR，写入 history，便于事后看收敛。

产物：
    data/csi800/ckpt/csi800_ep{0..9}.pkl
    data/csi800/train_history.pkl
"""
import os
import pickle
import sys
import time
from datetime import datetime

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "MASTER-master"))
sys.path.insert(0, os.path.join(ROOT, "code"))
from master import MASTERModel  # noqa: E402

OUT = os.path.join(ROOT, "data", "csi800")
CKPT = os.path.join(OUT, "ckpt")
HIST = os.path.join(OUT, "train_history.pkl")
N_EPOCH = 10


def log(msg):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "train.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    os.makedirs(CKPT, exist_ok=True)
    log("加载数据集")
    with open(os.path.join(OUT, "master", "csi800_dl_train.pkl"), "rb") as f:
        dl_train = pickle.load(f)
    with open(os.path.join(OUT, "master", "csi800_dl_valid.pkl"), "rb") as f:
        dl_valid = pickle.load(f)
    log(f"train 样本 {len(dl_train)}，valid 样本 {len(dl_valid)}")

    model = MASTERModel(
        d_feat=158, d_model=256, t_nhead=4, s_nhead=2,
        T_dropout_rate=0.5, S_dropout_rate=0.5,
        beta=2,                       # 论文 CSI800 用 beta=2
        gate_input_start_index=158, gate_input_end_index=221,
        n_epochs=N_EPOCH, lr=1e-5, GPU=0, seed=0,
        train_stop_loss_thred=0.95,
        save_path=CKPT, save_prefix="csi800",
    )

    # ---- 断点续跑：找已完成的最后一个 epoch ----
    done = [e for e in range(N_EPOCH) if os.path.exists(os.path.join(CKPT, f"csi800_ep{e}.pkl"))]
    start_ep = 0
    if done:
        last = max(done)
        model.model.load_state_dict(torch.load(os.path.join(CKPT, f"csi800_ep{last}.pkl"),
                                               map_location=model.device))
        start_ep = last + 1
        log(f"发现已有 checkpoint ep{last}，从 ep{start_ep} 继续")

    history = pickle.load(open(HIST, "rb")) if os.path.exists(HIST) else []

    for ep in range(start_ep, N_EPOCH):
        t0 = time.time()
        loader = model._init_data_loader(dl_train, shuffle=True, drop_last=True)
        train_loss = model.train_epoch(loader)
        model.fitted = ep                      # predict 里会打印 Epoch
        _, metrics = model.predict(dl_valid)   # 验证集指标
        torch.save(model.model.state_dict(), os.path.join(CKPT, f"csi800_ep{ep}.pkl"))

        rec = {"epoch": ep, "train_loss": float(train_loss),
               "valid_IC": float(metrics["IC"]), "valid_ICIR": float(metrics["ICIR"]),
               "valid_RIC": float(metrics["RIC"]), "valid_RICIR": float(metrics["RICIR"]),
               "minutes": round((time.time() - t0) / 60, 2)}
        history = [h for h in history if h["epoch"] != ep] + [rec]
        pickle.dump(sorted(history, key=lambda x: x["epoch"]), open(HIST, "wb"))
        log(f"ep{ep} train_loss {train_loss:.6f} | valid IC {metrics['IC']:.4f} "
            f"ICIR {metrics['ICIR']:.3f} | {rec['minutes']} 分钟")

    log("训练完成")


if __name__ == "__main__":
    main()
