# -*- coding: utf-8 -*-
"""
train_csi300_turnover.py —— 改进 A：换手率惩罚损失（CSI300）

要解决的问题
    纯 IC 损失把 IC 从 0.0573 提到 0.0656，但 top30 日均换手从 60% 涨到 78%，
    扣成本后净年化反而更差。原因是 IC 损失只看「排序对不对」，
    完全不管「排序明天会不会翻脸」。

做法
    每个 step 取相邻两个交易日 t、t+1：
      loss = 0.5*(IC损失_t + IC损失_{t+1}) + λ * Turnover_t
    Turnover_t = 0.5 * Σ |w_{t+1} - w_t|
      w 由当天预测分数的截面 z-score 经 softmax(τ) 得到，
      近似「按分数加权的持仓」，两天权重差异就是换手。
    这样模型在「排序准」和「排序稳定」之间做权衡。

为什么不用 top-k 硬权重
    top-k 不可微，无法反传；softmax 权重是可微的平滑近似，
    τ 越小越接近 top-k（这里取 0.2）。

产物
    data/master/ckpt_turnover/csi300_turnover_ep{0..9}.pkl
    data/master/ckpt_turnover/csi300_turnover_history.pkl
    data/pred_turnover.pkl             ep9 测试集预测
    data/pred_turnover_best.pkl        valid IC 最优轮预测
    data/metrics_turnover.pkl
"""
import os
import pickle
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "MASTER-master"))
sys.path.insert(0, os.path.join(ROOT, "code"))

from base_model import drop_extreme, zscore  # noqa: E402  官方标签处理
from master_ic import ic_loss  # noqa: E402  已实现的 IC 损失
from master import MASTERModel  # noqa: E402

DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(DATA, "master", "ckpt_turnover")
N_EPOCH = 10
LAMBDA = 0.3      # 换手惩罚权重（z-score 变化量约 0.5~1.0，取 0.3 约为 IC 损失的 15%~30%）
TAU = None        # 已改用 z-score 差分，不再用 softmax 温度


def log(msg):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(os.path.join(DATA, "turnover_train.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_model():
    """超参与 CSI300 基线完全一致（beta=5），唯一变化在损失函数。"""
    return MASTERModel(
        d_feat=158, d_model=256, t_nhead=4, s_nhead=2,
        T_dropout_rate=0.5, S_dropout_rate=0.5,
        beta=5, gate_input_start_index=158, gate_input_end_index=221,
        n_epochs=N_EPOCH, lr=1e-5, GPU=0, seed=0,
        train_stop_loss_thred=0.95,
        save_path=CKPT, save_prefix="csi300_turnover",
    )


def day_bounds(ds):
    """返回每个交易日的样本区间 [start, end)，数据集已按日期连续排列。"""
    dates = pd.DatetimeIndex(ds.index.get_level_values("datetime"))
    uniq, starts = np.unique(dates.values, return_index=True)
    ends = np.append(starts[1:], len(dates))
    return uniq, starts, ends


def make_batch(ds, sl):
    """把某天的样本索引拼成 (N, 8, 222) 张量。"""
    pos = ds.sample_pos[sl]
    rows = pos[:, None] + ds._offsets[None, :]
    return torch.from_numpy(ds.values[rows]).float()


def day_ic_and_weights(model, x, codes):
    """前向一天，返回 (IC损失, 截面 z-score, 有效样本的股票代码)。

    用 z-score 而不是 softmax 权重：
      τ=0.2 时 softmax 最大权重达 0.97（等于只持 1 只），
      而 z-score 是标准化的排序分数，做时间差分即为「排序漂移」的
      平滑代理，可微且不受股票数量影响。
    """
    feat = x[:, :, 0:-1]
    label = x[:, -1, -1]
    mask, label = drop_extreme(label)   # 注意：返回的 label 已按 mask 过滤过
    feat = feat[mask]
    if len(label) < 10:
        return None
    kept_codes = codes[np.asarray(mask.cpu() if hasattr(mask, "cpu") else mask, dtype=bool)]
    label = zscore(label)
    pred = model.model(feat)
    loss = ic_loss(pred, label)
    z = (pred - pred.mean()) / (pred.std() + 1e-8)
    return loss, z, kept_codes


def turnover_between(z1, z2, codes1, codes2):
    """两天截面 z-score 的平均绝对变化（只在两天都存在的股票上算）。

    直觉：分数变化越大，排名越容易翻动，次日需要调仓的幅度越大。
    """
    d1 = {c: i for i, c in enumerate(codes1)}
    idx2 = [i for i, c in enumerate(codes2) if c in d1]
    if len(idx2) < 10:
        return None
    idx1 = [d1[codes2[i]] for i in idx2]
    return (z1[idx1] - z2[idx2]).abs().mean()


def main():
    os.makedirs(CKPT, exist_ok=True)
    log("加载 CSI300 训练/验证集")
    dl_train = pickle.load(open(os.path.join(DATA, "master", "csi300_dl_train.pkl"), "rb"))
    dl_valid = pickle.load(open(os.path.join(DATA, "master", "csi300_dl_valid.pkl"), "rb"))
    uniq, starts, ends = day_bounds(dl_train)
    codes_all = dl_train.index.get_level_values("instrument")
    log(f"train 样本 {len(dl_train)}，交易日 {len(uniq)}")

    model = build_model()
    history = []
    for ep in range(N_EPOCH):
        t0 = time.time()
        model.model.train()
        ic_sum, tv_sum, n_step = 0.0, 0.0, 0
        # 随机遍历交易日，每天和它的下一天组成一对
        # 每个日对要做 2 次前向，所以只取一半的日对，
        # 保证每轮总前向次数与基线（2972 次）一致，训练时间可比。
        n_pairs = (len(uniq) - 1) // 2
        order = np.random.RandomState(1000 + ep).permutation(len(uniq) - 1)[:n_pairs]
        for t in order:
            sl_t = slice(starts[t], ends[t])
            sl_n = slice(starts[t + 1], ends[t + 1])
            x_t, x_n = make_batch(dl_train, sl_t), make_batch(dl_train, sl_n)

            r_t = day_ic_and_weights(model, x_t, codes_all[sl_t])
            r_n = day_ic_and_weights(model, x_n, codes_all[sl_n])
            if r_t is None or r_n is None:
                continue
            ic_t, z_t, c_t = r_t
            ic_n, z_n, c_n = r_n

            tv = turnover_between(z_t, z_n, c_t, c_n)
            if tv is None:
                continue

            loss = 0.5 * (ic_t + ic_n) + LAMBDA * tv
            model.train_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.model.parameters(), 3.0)
            model.train_optimizer.step()

            ic_sum += float((0.5 * (ic_t + ic_n)).detach())
            tv_sum += float(tv.detach())
            n_step += 1

        ckpt = os.path.join(CKPT, f"csi300_turnover_ep{ep}.pkl")
        torch.save(model.model.state_dict(), ckpt)
        model.fitted = ep
        _, m = model.predict(dl_valid)
        rec = dict(epoch=ep, ic_loss=ic_sum / n_step, turnover_pen=tv_sum / n_step,
                   valid_IC=m["IC"], valid_ICIR=m["ICIR"],
                   valid_RIC=m["RIC"], valid_RICIR=m["RICIR"],
                   minutes=round((time.time() - t0) / 60, 2))
        history.append(rec)
        pickle.dump(history, open(os.path.join(CKPT, "csi300_turnover_history.pkl"), "wb"))
        log(f"ep{ep} IC损失 {rec['ic_loss']:.4f} 惩罚换手 {rec['turnover_pen']:.4f} | "
            f"valid IC {m['IC']:.4f} ICIR {m['ICIR']:.3f} | {rec['minutes']} 分钟")

    # ---- 测试集：ep9 + valid 最优轮 ----
    dl_test = pickle.load(open(os.path.join(DATA, "master", "csi300_dl_test.pkl"), "rb"))
    valid_ic = {h["epoch"]: h["valid_IC"] for h in history}
    best_ep = max(valid_ic, key=valid_ic.get)
    print(f"best-valid 轮次 ep{best_ep}", flush=True)

    metrics = {}
    for tag, e in [("ep9", N_EPOCH - 1), ("best", best_ep)]:
        m = build_model()
        m.model.load_state_dict(torch.load(os.path.join(CKPT, f"csi300_turnover_ep{e}.pkl"),
                                           map_location=m.device))
        m.fitted = e
        pred, met = m.predict(dl_test)
        pred.to_pickle(os.path.join(DATA, f"pred_turnover{'' if tag == 'ep9' else '_best'}.pkl"))
        metrics[tag] = {k: float(met[k]) for k in ["IC", "ICIR", "RIC", "RICIR"]}
        log(f"{tag}(ep{e}) 测试集 " + " ".join(f"{k} {v:.4f}" for k, v in metrics[tag].items()))

    metrics["best_epoch"] = int(best_ep)
    pickle.dump(metrics, open(os.path.join(DATA, "metrics_turnover.pkl"), "wb"))
    log("完成")


if __name__ == "__main__":
    main()
