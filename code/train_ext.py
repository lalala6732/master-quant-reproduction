# -*- coding: utf-8 -*-
"""
train_ext.py —— 在扩展数据集上训练（最新重训 / 尾部排序损失 / 长持有期标签）

统一入口，避免为每个实验复制一份训练脚本。唯一变化的维度用参数控制：
    --mode retrain          用 2008-2023 训练、2024H1 验证、2024-07~2026-09 测试
    --label_days 5/10/20    标签持有期（长持有期实验）
    --loss mse/ic/ic_tail/ic_rank
    --tag                    产物目录名，例如 csi300_retrain_mse

对照原则（答辩会用）：
    同一份数据、同一套超参、同一个 seed，只改一个变量（损失或标签），
    因此差异可以归因于该变量，而不是调参。

产物：
    data/ext/ckpt_{tag}/{tag}_ep{0..9}.pkl
    data/ext/ckpt_{tag}/{tag}_history.pkl
    data/ext/train_{tag}.log

用法：
    python code/train_ext.py --universe csi300 --mode retrain --loss mse --tag csi300_retrain_mse
    python code/train_ext.py --universe csi300 --mode retrain --loss ic_tail --tag csi300_retrain_tail
    python code/train_ext.py --universe csi300 --mode retrain --loss ic --label_days 20 --tag csi300_retrain_h20
"""
import argparse
import os
import pickle
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "MASTER-master"))
sys.path.insert(0, os.path.join(ROOT, "code"))

from master import MASTERModel            # noqa: E402
from master_ic import MASTERICModel      # noqa: E402
from master_rank import MASTERRankModel  # noqa: E402

EXT_DIR = os.path.join(ROOT, "data", "ext")


class _OneGate(nn.Module):
    """门控消融专用：输出全 1，等价于「不用市场状态对特征加权」。

    与 notebook Block 8 的推理时消融不同，这里是从零重训，
    因此得到的是严格的架构消融证据（同数据、同超参、同训练轮数）。
    """

    def __init__(self, d_output):
        super().__init__()
        self.d_output = d_output

    def forward(self, x):
        return torch.ones(x.shape[0], self.d_output, device=x.device)


def apply_ablation(model, kind):
    """在模型构建完成后替换模块；只用于消融实验，正常训练传 none。"""
    if kind in (None, "", "none"):
        return
    net = model.model
    if kind == "gate":
        # Gate 的 d_output 就是因子维度 158；也可以直接用 gate_input_start_index
        net.feature_gate = _OneGate(net.feature_gate.d_output)
    elif kind == "S":
        # 层顺序固定：[Linear, PosEnc, TAttention, SAttention, TemporalAttention, Linear]
        assert type(net.layers[3]).__name__ == "SAttention", "层顺序变了，先检查 master.py"
        net.layers[3] = nn.Identity()
    elif kind == "T":
        assert type(net.layers[2]).__name__ == "TAttention", "层顺序变了，先检查 master.py"
        net.layers[2] = nn.Identity()
    else:
        raise ValueError(f"未知消融类型: {kind}")


def log(msg, log_path):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_model(args, ckpt_dir):
    """按损失类型选模型类；网络结构与预测代码完全一致，只是 loss_fn 不同。"""
    kw = dict(
        d_feat=158, d_model=256, t_nhead=4, s_nhead=2,
        T_dropout_rate=0.5, S_dropout_rate=0.5,
        beta=5 if args.universe == "csi300" else 2,
        gate_input_start_index=158, gate_input_end_index=221,
        n_epochs=args.epochs, lr=1e-5, GPU=0, seed=0,
        train_stop_loss_thred=0.95,
        save_path=ckpt_dir, save_prefix=args.tag,
    )
    if args.loss == "ic":
        return MASTERICModel(loss_type="ic", **kw)
    if args.loss in ("ic_tail", "ic_rank", "ic_tail_rank"):
        return MASTERRankModel(loss_type=args.loss, lam_tail=args.lam_tail,
                               lam_rank=args.lam_rank, topk=args.topk, tau=args.tau, **kw)
    return MASTERModel(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", choices=["csi300", "csi800"], required=True)
    ap.add_argument("--mode", default="retrain", choices=["retrain", "frozen"])
    ap.add_argument("--loss", default="mse",
                    choices=["mse", "ic", "ic_tail", "ic_rank", "ic_tail_rank"])
    ap.add_argument("--label_days", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lam_tail", type=float, default=0.1,
                    help="尾部损失权重；0.1 时约与 IC 损失同量级")
    ap.add_argument("--lam_rank", type=float, default=0.1)
    ap.add_argument("--topk", type=int, default=30, help="尾部损失关注的股票数")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ablate", default="none", choices=["none", "gate", "S", "T"],
                    help="严格架构消融：去掉市场门控/股票注意力/时间注意力后从零重训")
    args = ap.parse_args()

    ds_dir = os.path.join(EXT_DIR, f"{args.universe}_{args.mode}")
    suffix = "" if args.label_days == 5 else f"_{args.label_days}d"
    ckpt_dir = os.path.join(EXT_DIR, f"ckpt_{args.tag}")
    os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(EXT_DIR, f"train_{args.tag}.log")

    with open(os.path.join(ds_dir, f"dl_train{suffix}.pkl"), "rb") as f:
        dl_train = pickle.load(f)
    with open(os.path.join(ds_dir, f"dl_valid{suffix}.pkl"), "rb") as f:
        dl_valid = pickle.load(f)
    log(f"加载完成：train {len(dl_train)} 样本，valid {len(dl_valid)} 样本，"
        f"标签 {args.label_days} 日，损失 {args.loss}", log_path)

    model = build_model(args, ckpt_dir)
    apply_ablation(model, args.ablate)
    if args.ablate != "none":
        log(f"架构消融已生效：去掉 {args.ablate}", log_path)

    # 断点续跑：pid 里记录已完成轮次，避免重跑
    done = [e for e in range(args.epochs)
            if os.path.exists(os.path.join(ckpt_dir, f"{args.tag}_ep{e}.pkl"))]
    start_ep = max(done) + 1 if done else 0
    if start_ep:
        last = start_ep - 1
        model.model.load_state_dict(torch.load(
            os.path.join(ckpt_dir, f"{args.tag}_ep{last}.pkl"), map_location=model.device))
        log(f"发现 ep{last}，从 ep{start_ep} 继续", log_path)

    hist_path = os.path.join(ckpt_dir, f"{args.tag}_history.pkl")
    history = pickle.load(open(hist_path, "rb")) if os.path.exists(hist_path) else []

    for ep in range(start_ep, args.epochs):
        t0 = time.time()
        loader = model._init_data_loader(dl_train, shuffle=True, drop_last=True)
        train_loss = model.train_epoch(loader)
        model.fitted = ep
        _, m = model.predict(dl_valid)
        torch.save(model.model.state_dict(),
                   os.path.join(ckpt_dir, f"{args.tag}_ep{ep}.pkl"))

        rec = {"epoch": ep, "train_loss": float(train_loss),
               "valid_IC": float(m["IC"]), "valid_ICIR": float(m["ICIR"]),
               "valid_RIC": float(m["RIC"]), "valid_RICIR": float(m["RICIR"]),
               "minutes": round((time.time() - t0) / 60, 2)}
        history = [h for h in history if h["epoch"] != ep] + [rec]
        pickle.dump(sorted(history, key=lambda x: x["epoch"]), open(hist_path, "wb"))
        log(f"ep{ep} loss {train_loss:.4f} | valid IC {m['IC']:.4f} "
            f"ICIR {m['ICIR']:.3f} | {rec['minutes']} 分钟", log_path)

    log("训练完成", log_path)


if __name__ == "__main__":
    main()
