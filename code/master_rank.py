# -*- coding: utf-8 -*-
"""
master_rank.py —— 改进三：尾部排序损失（tail listwise ranking loss）

为什么要做这个（动机来自我们自己的诊断）
    现有 IC 损失优化的是「全截面排序相关性」，但 top30 策略只买分数最高的 30 只。
    尾部诊断（data/tail_quality.csv）显示：IC 从 0.0573 提到 0.0656，
    但买入 30 只的实际收益没有提升、命中率仍只有 13%~14%。
    也就是说，IC 的增益集中在中段排序，没有传导到最右尾部。
    所以这里直接对「尾部」下手，而不是再做一个和 IC 高度共线的 RankIC 损失。

两种损失
    1) rank_ic_loss     ：1 - Pearson(pred, rank(label))，等价于最大化 Spearman（RankIC）。
                          它比 IC 损失更看重排序、对异常值更稳健，但仍作用于全截面。
    2) tail_listwise_loss：只对当天标签最高的 topk 只做 softmax 交叉熵，
                          即「把概率质量推到真正的头部股票上」。
                          这是本改进的主方案，直接对准 top30 策略。

实现细节
    - 先把预测做截面 z-score 再进 softmax，避免温度 τ 依赖分数绝对尺度；
    - 减去 log(n) 使均匀分布时损失为 0，便于和 IC 损失按 λ 相加；
    - 只改 loss_fn，网络结构、训练循环、预测完全复用官方实现（单变量对照）。

用法（由 train_ext.py 调用，不单独运行）：
    loss_type = "ic"            → 纯 IC（对照）
    loss_type = "ic_tail"       → IC + λ * 尾部损失（主方案）
    loss_type = "ic_rank"       → IC + λ * RankIC 损失（补充对照）
"""
import math

import torch

from master import MASTERModel
from master_ic import ic_loss


def rank_ic_loss(pred, label, eps=1e-8):
    """RankIC 损失 = 1 - Pearson(pred, rank(label))。

    argsort 两次得到 0..n-1 的秩（第一次给排序位置，第二次给名次）。
    秩是常数，不对它求梯度；梯度只流向 pred，因此可直接反传。
    """
    rank = torch.argsort(torch.argsort(label)).float()
    p = pred - pred.mean()
    r = rank - rank.mean()
    return 1 - (p * r).sum() / (p.norm() * r.norm() + eps)


def tail_listwise_loss(pred, label, topk=30, tau=0.5, eps=1e-8):
    """尾部 listwise 交叉熵：只惩罚「真正的前 topk 只被排到后面」。

    pred:  (n,) 当天全部股票（已 drop_extreme + zscore 标签）
    label: (n,)
    topk:  每天关注的头部股票数，与策略 top30 对齐
    tau:   softmax 温度，越小越接近硬 top-k（0.5 在标准化分数上是稳的）
    """
    n = pred.numel()
    k = min(topk, n)
    if k < 2:
        return torch.zeros((), device=pred.device)

    # 标准化后再 softmax：模型输出尺度会随训练变化，不标准化会让 τ 失去意义
    z = (pred - pred.mean()) / (pred.std() + eps)
    logp = torch.log_softmax(z / tau, dim=0)

    # 当天标签最高的 k 只（标签已 zscore，等价于按原始收益排序）
    idx = torch.topk(label, k, largest=True).indices
    # 减去均匀分布的损失 log(n)：均匀时该项为 0，训练中为负（越负说明头部概率越高）
    return -logp[idx].mean() - math.log(n)


class MASTERRankModel(MASTERModel):
    """只替换 loss_fn 的 MASTER：保证与基线是严格单变量对照。"""

    def __init__(self, *args, loss_type="ic_tail", lam_tail=0.1,
                 lam_rank=0.1, topk=30, tau=0.5, **kwargs):
        self.loss_type = loss_type
        self.lam_tail = lam_tail
        self.lam_rank = lam_rank
        self.topk = topk
        self.tau = tau
        super().__init__(*args, **kwargs)

    def loss_fn(self, pred, label):
        # 官方训练循环已做 drop_extreme + zscore，这里只兜底过滤 NaN
        mask = ~torch.isnan(label)
        pred, label = pred[mask], label[mask]

        if self.loss_type == "mse":
            return ((pred - label) ** 2).mean()

        loss = ic_loss(pred, label)
        if self.loss_type == "ic":
            return loss
        if self.loss_type == "ic_tail":
            return loss + self.lam_tail * tail_listwise_loss(
                pred, label, topk=self.topk, tau=self.tau)
        if self.loss_type == "ic_rank":
            return loss + self.lam_rank * rank_ic_loss(pred, label)
        if self.loss_type == "ic_tail_rank":
            return (loss
                    + self.lam_tail * tail_listwise_loss(pred, label, topk=self.topk, tau=self.tau)
                    + self.lam_rank * rank_ic_loss(pred, label))
        raise ValueError(f"未知 loss_type: {self.loss_type}")
