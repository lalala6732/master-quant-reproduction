# -*- coding: utf-8 -*-
"""MASTER 改进：把训练目标从 MSE 换成 IC（逐日 Pearson 相关）损失。

设计原则：官方 code/MASTER-master/ 下的三个文件一行不改。
本模块通过继承 MASTERModel，仅重写 loss_fn，其余（网络结构、优化器、
训练循环、预测与指标计算）完全复用官方实现，保证对照实验唯一变量就是损失函数。

原理：
  MSE 优化的是「预测值与标签的逐点距离」，但选股策略只关心「谁排在前面」。
  两者并不等价：MSE 小不代表排序对，尤其标签已按天 zscore 之后，
  MSE 会把大量梯度浪费在拟合每只股票的精确收益数值上。
  IC 损失直接优化「预测与标签的截面相关性」，与选股目标、与论文的 IC/IR 评价口径一致。
"""
import os
import pickle

import numpy as np
import pandas as pd
import torch

from master import MASTERModel


def ic_loss(pred, label, eps=1e-8):
    """逐日 IC 损失 = 1 - Pearson(pred, label)，取值 [0, 2]，越小越好。

    与 qlib.contrib.meta.data_selection.utils.ICLoss 的思路一致：
    先去均值（ Pearson 的分子分母都只需中心化后的向量），再算余弦式相关系数。
    梯度会同时流向 pred 的每一只股票，因此整天的股票被当作一个整体来优化。
    """
    pred = pred - pred.mean()
    label = label - label.mean()
    denom = pred.norm() * label.norm() + eps
    corr = (pred * label).sum() / denom
    return 1 - corr


class MASTERICModel(MASTERModel):
    """与官方 MASTERModel 的唯一区别：训练损失可切换。

    loss_type:
      "mse"     —— 官方原版（均方误差），用于对照；
      "ic"      —— 纯 IC 损失（本项目的改进）；
      "mse_ic"  —— MSE + ic_weight * IC 损失，混合目标，用于补充消融。
    """

    def __init__(self, *args, loss_type="ic", ic_weight=1.0, **kwargs):
        self.loss_type = loss_type
        self.ic_weight = ic_weight
        super().__init__(*args, **kwargs)

    def loss_fn(self, pred, label):
        # 与官方一致：先剔除 NaN 标签，避免缺失值污染相关系数
        mask = ~torch.isnan(label)
        pred, label = pred[mask], label[mask]

        if self.loss_type == "mse":
            return ((pred - label) ** 2).mean()

        il = ic_loss(pred, label)
        if self.loss_type == "ic":
            return il
        if self.loss_type == "mse_ic":
            return ((pred - label) ** 2).mean() + self.ic_weight * il
        raise ValueError(f"未知 loss_type: {self.loss_type}")


def fit_epochs(model, dl_train, dl_valid, n_epochs, ckpt_dir, prefix, seed=0,
               stop_loss_thred=None):
    """通用逐 epoch 训练循环：每轮存 checkpoint + 记录 valid 指标。

    与官方 fit() 的差别只有两点：
      1) 每个 epoch 都存权重（官方只在 loss <= 阈值时存一次，本数据上阈值不可达）；
      2) 返回 history 便于事后诊断。
    训练本身仍调用官方 train_epoch()，不改动任何训练细节。
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    history = []
    for ep in range(n_epochs):
        train_loss = model.train_epoch(model._init_data_loader(dl_train, shuffle=True, drop_last=True))
        model.fitted = ep
        ckpt = os.path.join(ckpt_dir, f"{prefix}_ep{ep}.pkl")
        torch.save(model.model.state_dict(), ckpt)

        _, m = model.predict(dl_valid)
        rec = dict(epoch=ep, train_loss=train_loss, valid_IC=m["IC"], valid_ICIR=m["ICIR"],
                   valid_RIC=m["RIC"], valid_RICIR=m["RICIR"], ckpt=ckpt)
        history.append(rec)
        print(f"[{prefix}] Epoch {ep} | loss {train_loss:.4f} | valid IC {m['IC']:.4f} "
              f"ICIR {m['ICIR']:.3f} | RIC {m['RIC']:.4f}", flush=True)

        # stop_loss_thred=None 表示不做早停，严格跑满 n_epochs（与基线同一预算口径）
        if stop_loss_thred is not None and train_loss <= stop_loss_thred:
            print("触发早停阈值，结束训练")
            break

    with open(os.path.join(ckpt_dir, f"{prefix}_history.pkl"), "wb") as f:
        pickle.dump(history, f)
    return history
