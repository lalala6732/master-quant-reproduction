# MASTER 复现与改进（A 股收益预测 · 量化金融与深度学习期末项目）

本仓库复现 MASTER（Market-Guided Stock Transformer, AAAI-2024）在 A 股 CSI300 / CSI800 上的收益预测，并在其基础上做两项损失函数改进（IC 相关性损失、换手惩罚损失），最后用 Qlib 完成从"预测指标 → 扣费实盘指标"的完整验证与制度摩擦归因。

---

## 1 环境配置

| 项目 | 说明 |
|---|---|
| Python 环境 | Conda 环境 `qlib_course`（CPU 运行，无需 GPU） |
| 解释器 | `D:\Anaconda3\envs\qlib_course\python.exe` |
| 关键依赖 | `qlib`、`torch`（CPU）、`pandas`、`numpy`、`matplotlib` |
| 操作系统 | Windows 10/11，PowerShell |

> 所有脚本默认用上面的解释器运行。若你的路径不同，请修改脚本顶部的 `ROOT` 与 `qlib_bin` 路径常量（见第 7 节"路径与硬编码"）。

---

## 2 数据准备

1. **Qlib 二进制数据**：本项目的行情与特征来自本地 Qlib 数据目录  
   `D:\量化投资课程\Chapter_2_case\Chapter_2_case\qlib_bin`
2. **CSI300 数据**：已在 `data/*.pkl`（`csi300_dl_train/valid/test.pkl`、`market_63.pkl` 等）。
3. **CSI800 数据**：需先构建（见第 5 节步骤 1）。构建产物：
   - `data/csi800/alpha158/{year}.pkl`（Alpha158 特征，按年缓存、断点续跑）
   - `data/csi800/panel_222.pkl`（221 维特征 + 标签，约 1.98 GB）
   - `data/csi800/master/csi800_dl_{train,valid,test}.pkl`（按时间切分）

> **数据披露**：CSI800 在 2008–2011 年每日成分覆盖约 250–270 只（数据源限制），2012 年起接近 800 只；此局限已在论文第 7.3 节如实说明。

---

## 3 目录结构

```
期末项目/
├─ code/                      # 全部脚本（详见第 6 节）
│  └─ MASTER-master/          # 官方原始代码（未改动）与 framework.png
├─ data/                      # 所有中间产物与结果（pkl / csv）
│  └─ csi800/                 # CSI800 数据、checkpoint、回测结果
├─ figures/                   # 论文用图（PNG，由 make_figures.py 生成）
├─ 参考文献原文/              # 6 篇 2024–2026 参考文献 PDF
├─ 01_数据与特征.ipynb ... 06_补充回测.ipynb   # CSI300 复现 Notebook
├─ 论文正文.md                # 论文主稿
├─ 实验记录_CSI800.md         # 所有实验数字的出处（可核验）
└─ README.md
```

---

## 4 指标与口径

- **预测层**：IC / ICIR / RankIC / RankICIR（ICIR 用总体标准差 ddof=0 对齐官方）。
- **回测层**：年化收益、超额 AR、IR、最大回撤、日均换手。
- **持仓口径**：`top30`（topk=30, n_drop=30，每日全换，对应论文口径）；`50/5`（topk=50, n_drop=5，温和调仓，对应 Qlib 口径）。
- **成本档位**：0=零成本；1=A 股（买 0.15% / 卖 0.25% / 最低 5 元）；2=美股（双边 0.02%，无最低）。
- **涨跌停**：默认 `limit_threshold=0.095`；摩擦实验可选 ±20% / 近似无限制。

---

## 5 运行顺序（复现主结果）

> 在项目根目录 `d:\量化投资课程\期末项目` 下依次执行。命令用 `powershell`。

```powershell
$PY = "D:\Anaconda3\envs\qlib_course\python.exe"

# 1) 构建 CSI800 数据（Alpha158 按年断点续跑，首次约 3 小时；已存在则跳过）
& $PY code\build_csi800.py

# 2) 训练 CSI800（10 epoch，CPU 约 3 小时）
& $PY code\train_csi800.py

# 3) CSI800 逐 epoch 测试集评估（挑 best-valid）
& $PY code\predict_csi800_all.py

# 4) 全部回测（CSI800 4 组 + 中美摩擦 6 组 + 换手惩罚 4 组；每组独立进程，稳定）
& $PY code\bt_all.py

# 5) 改进二：换手惩罚训练 + 预测（CSI300，约 1.5 小时）
& $PY code\train_csi300_turnover.py

# 6) 改进 B：分行情切片
& $PY code\regime_slice.py

# 7) 生成论文用图（8 张 PNG → figures/）
& $PY code\make_figures.py
```

**CSI300 复现**（IC 0.0653、ICIR 0.4377 等）在 `01_数据与特征.ipynb` ~ `04_结果分析.ipynb` 中逐步完成，可用 `启动Jupyter.bat` 启动后按编号顺序运行。

---

## 6 关键脚本说明

| 脚本 | 作用 |
|---|---|
| `code/build_csi800.py` | CSI800 Alpha158 特征构建（按年断点续跑）+ panel + 时间切分 |
| `code/train_csi800.py` | CSI800 训练 10 epoch（自写循环，逐轮存 checkpoint） |
| `code/predict_csi800_all.py` | 10 个 epoch 全部在测试集评估，挑 best-valid |
| `code/master_ic.py` | 改进一：继承官方模型、仅重写 `loss_fn` 为 IC 损失（mse/ic/mse_ic 可切换） |
| `code/train_csi300_turnover.py` | 改进二：换手惩罚损失训练 + 生成预测 |
| `code/bt_one.py` | 单组回测 worker（一组一个独立进程，规避 Qlib 多组崩溃） |
| `code/bt_all.py` | 逐组调度 `bt_one.py` 并合并结果为 CSV/pkl |
| `code/regime_slice.py` | 分行情（2020H2 / 2021 / 2022）切片归因 |
| `code/make_figures.py` | 从已有 pkl/csv 生成论文 8 张图 |

---

## 7 注意事项

1. **Qlib 多组回测会崩溃**：同一进程连续调用 `backtest()` 会触发 `0xC0000005`，因此必须用 `bt_one.py` + `bt_all.py` 的"每组独立子进程"模式，**不要**在单个脚本里循环跑多组回测。
2. **路径与硬编码**：各脚本顶部有 `ROOT`（项目根）与 `qlib_bin`（Qlib 数据）两个路径常量，迁移环境时只需改这两处。
3. **单 seed 声明**：全部实验 seed=0，非 5 seed 均值，结论为方向性证据（详见论文第 7.1 节）。
4. **算力**：全程 CPU；CSI800 训练约 3 小时、换手惩罚训练约 1.5 小时。训练期间请将 Windows 电源设置改为"从不睡眠"，否则会因休眠大幅拖慢（曾出现 ep6 耗时 263 分钟）。

---

## 8 主结果速查（全部可在 `data/` 核验）

| 结果 | 数值 | 产物 |
|---|---|---|
| CSI300 复现 IC / ICIR | 0.0653 / 0.4377（对齐作者） | `pred_baseline.pkl` |
| CSI800 复现 IC / ICIR | 0.0385 / 0.325 | `data/csi800/metrics_csi800.pkl` |
| IC 损失（CSI300） | IC 0.0573→0.0656，ICIR +22.4% | `data/metrics_ic.pkl` |
| 换手惩罚 top30 扣费净年化 | −4.65% → **+10.41%**（换手 13.4%） | `data/backtest_turnover.csv` |
| 中美摩擦归因 | 成本 ≈29.8pp，涨跌停 <0.5pp | `data/friction_sensitivity.csv` |
| 分行情 | IC 改进熊市占优（2022 +16.20%） | `data/regime_slice.csv` |
