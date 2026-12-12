# -*- coding: utf-8 -*-
"""DailyWindowDataset：与 MASTER 官方 base_model.py 配套的最小数据集类。

为什么需要它：
    官方 main.py 用 pickle.load 直接读 train/valid/test，得到一个有
    get_index() / __len__ / __getitem__ 的对象（qlib 内部的 TSDatasetH）。
    官方的数据生成代码没开源，我们按同样接口自己实现一个，
    这样 master.py / base_model.py 一行都不用改。

存储方式（省内存的关键）：
    不展开存 (N, 8, 222)——那会占 8 倍空间（约 8GB）。
    只存一张 2D 大表 values (行数, 222)，每行是「一只股票的一天」，
    同一股票的行连续、按时间升序，所以「过去 8 天」就是连续的行切片。
    取样时按行号动态拼窗口。

pickle 注意：
    类必须定义在这个独立模块里（不能写在 notebook 里），
    否则 pickle 反序列化时找不到类。加载前把本文件所在目录加入 sys.path。
"""
import numpy as np


class DailyWindowDataset:
    def __init__(self, values, sample_pos, index, window=8):
        """
        values:     (行数, 222) float32。222 = 158 Alpha158 + 63 市场 + 1 标签（最后一列）
        sample_pos: (样本数,) int。每个样本是「窗口最后一天」在 values 里的行号
        index:      pandas MultiIndex (instrument, datetime)，与 sample_pos 一一对应，
                    且按日期分组连续（官方 DailyBatchSamplerRandom 按天切 batch 依赖这个顺序）
        window:     回看天数，论文用 8
        """
        self.values = values
        self.sample_pos = sample_pos
        self.index = index
        self.window = window
        self._offsets = np.arange(-(window - 1), 1)   # [-7, ..., 0]

    def get_index(self):
        return self.index

    def __len__(self):
        return len(self.sample_pos)

    def __getitem__(self, idx):
        # idx 是官方 DailyBatchSamplerRandom 给出的「某一天全部样本」的位置数组
        pos = self.sample_pos[idx]                       # (n,)
        rows = pos[:, None] + self._offsets[None, :]     # (n, 8)：每行往前数 8 天的行号
        return self.values[rows]                         # (n, 8, 222)，DataLoader 再转成 tensor
