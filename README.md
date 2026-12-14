# MASTER 复现与改进：A 股收益预测（人工智能驱动的量化投资 · 期末项目）

复现 MASTER（Market-Guided Stock Transformer, AAAI-2024）在 A 股 CSI300 / CSI800 上的收益预测，
并在其基础上做三项损失函数改进与严格消融，最后用 Qlib 完成"预测指标 → 扣费组合指标"的完整验证。
本项目额外把模型外推到 2023-01 至 2026-09 的最新行情，检验原结论在新数据上是否仍然成立。

**仓库地址**：https://github.com/lalala6732/master-quant-reproduction （Public，可直接克隆）

论文与展示材料同在仓库根目录：`论文正文.pdf`、`汇报PPT_最终版-刘佳琪.pptx`。

---

## 1 仓库结构

```
期末项目/
├─ code/                        # 全部实验脚本（见第 6 节）
│  ├─ MASTER-master/            # 官方开源实现（MIT 许可，未改动，见第 9 节）
│  ├─ master_ic.py              # 改进一：IC 相关性损失
│  ├─ master_rank.py            # 改进三：尾部排序损失
│  ├─ build_ext.py              # 扩展数据集构建
│  ├─ train_ext.py              # 统一训练入口（损失/标签/消融可切换）
│  ├─ predict_ext.py            # 样本外预测
│  ├─ eval_ext.py               # 分年度 IC、尾部诊断、十分层
│  ├─ bt_one_ext.py             # 单组回测 worker
│  └─ bt_ext_all.py             # 回测调度器
├─ data/                        # 中间产物（pkl/权重不进仓库，见第 4 节）
│  ├─ *.csv                     # ★ 论文 5.1–5.5 数字来源（已随仓库提交）
│  ├─ csi800/*.csv              # ★ 论文 5.6 数字来源（已随仓库提交）
│  └─ ext/*.csv                 # ★ 论文 5.7–5.10 数字来源（已随仓库提交）
├─ figures/                     # 论文插图（PNG）
├─ 01_数据与特征.ipynb … 06_补充回测.ipynb   # 复现过程记录
├─ 论文正文.md / .docx / .pdf   # 论文源稿与成品
├─ 实验记录_CSI800.md           # 实验数字出处，逐项可核验
├─ requirements.txt             # 依赖清单
└─ README.md
```

**文件与论文的对应关系**

| 论文位置 | 由谁产出 | 结果文件 |
|---|---|---|
| 5.1–5.5 复现、两项改进、摩擦归因 | `01`–`04` notebook | `data/backtest_*.csv`、`data/metrics_ic.pkl` |
| 5.6 CSI800 泛化 | `05`、`06` notebook + `train_csi800.py`、`bt_all.py` | `data/csi800/*.csv` |
| 5.7 严格消融 | `train_ext.py --ablate gate` | `data/ext/eval_retrain_csi300.csv`、`bt_retrain_csi300.csv` |
| 5.8 尾部排序损失 | `train_ext.py --loss ic_tail` | 同上 |
| 5.9 冻结权重外推 2023–2026 | `predict_ext.py`、`eval_ext.py`、`bt_ext_all.py --stage frozen_csi300` | `data/ext/eval_frozen_csi300.csv`、`bt_frozen_csi300.csv` |
| 5.10 全样本重训 | `build_ext.py --mode retrain` 起全链路 | `data/ext/eval_retrain_csi300.csv`、`bt_retrain_csi300.csv` |

---

## 2 环境配置

```powershell
# 1) 建虚拟环境（Python 3.12）
conda create -n qlib_course python=3.12 -y
conda activate qlib_course

# 2) 装依赖
pip install -r requirements.txt
```

- 全程 **CPU**，16 GB 内存即可跑完全部实验；不需要 GPU。
- 训练时长参考：单模型 10 epoch 约 8–20 分钟/epoch（视 CPU 而定），扩展实验全部跑完约 8–10 小时。
- 训练期间请把 Windows 电源计划设为"从不睡眠"，休眠会显著拖慢甚至中断训练。

---

## 3 快速自检

装完环境后，先跑一条最轻量的命令确认路径与依赖都正常：

```powershell
python code/eval_ext.py --help
```

能正常打印参数说明，说明 Python 环境、`pandas`、`numpy` 与项目路径解析都没问题（脚本的根目录由 `__file__` 自动推导，不需要手工改路径）。

---

## 4 数据准备

### 4.1 需要两份数据

| 数据 | 用途 | 获取方式 |
|---|---|---|
| Qlib 二进制行情 `qlib_bin` | Alpha158 特征、回测价格、指数基准 | 课程提供 / Qlib 官方 `qlib dump` 生成 |
| 项目中间数据（`data/*.pkl`） | 训练用的面板数据 | **网盘下载**（见 4.2） |

### 4.2 网盘数据

> **待补充**：网盘链接与提取码。下载后解压到项目根目录，保持下表的目录结构不变。
> 链接：`<在此填入网盘链接与提取码>`

| 网盘包内容 | 体积 | 解压到 | 说明 |
|---|---|---|---|
| 中间数据 | ≈ 9.5 GB | `data/ext/`、`data/csi800/` | 由代码从 qlib 行情构建，可直接用于训练 |
| 模型权重 | ≈ 153 MB | `data/ext/ckpt_*/` | 5 个模型 × 10 轮，拿到后可跳过训练直接预测 |
| 结果表 | 已随仓库提交 | `data/**/*.csv` | 论文全部数字与插图的来源，无需下载 |

拿到权重后可直接复现论文 5.7–5.10 的回测数字，不需重训（重训 5 个模型约 8–10 小时）。

若不想下载中间数据，也可以从 qlib 行情完整重建（见第 5 节步骤 B），耗时约 1–3 小时。

### 4.3 指定 Qlib 数据目录

qlib 行情目录在项目之外，无法自动推导，因此改为读环境变量：

```powershell
# 临时生效（当前窗口）
$env:QLIB_DIR = "D:\量化投资课程\Chapter_2_case\Chapter_2_case\qlib_bin"

# 永久生效（可选）
[Environment]::SetEnvironmentVariable("QLIB_DIR", "D:\...\qlib_bin", "User")
```

未设置时会回落到脚本内的默认路径，因此在本机可直接运行。

### 4.4 数据披露

- CSI800 在 2008–2011 年每日成分覆盖约 250–270 只（数据源限制），2012 年起接近 800 只。
- 训练标签为 5 日收益，并对每个截面剔除上下各 2.5% 的极端值后做 z-score（与原文一致）；20 日标签实验单独说明。
- 上述处理均已在论文第 5 节"数据介绍"中披露并论证合理性。

---

## 5 复现步骤

> 以下命令均在项目根目录执行，`python` 指第 2 节创建的环境。

### A. 原始复现（论文 5.1–5.6）

按编号顺序运行 notebook，得到 CSI300 复现结果与 CSI800 泛化结果：

```powershell
jupyter notebook
# 依次执行 01 → 02 → 03 → 04（CSI300），05 → 06（CSI800）
```

### B. 扩展数据集构建（论文 5.9、5.10）

```powershell
# 冻结模式：标准化统计量截止 2020-03，用于"旧模型外推"检验
python code/build_ext.py --universe csi300 --mode frozen

# 重训模式：训练集到 2023-12-31，用于"数据更新后重新训练"
python code/build_ext.py --universe csi300 --mode retrain
```

产物位于 `data/ext/`：`panel_*.pkl`、`dl_train/valid/test.pkl`、5/10/20 日标签。

### C. 训练（单变量对照，唯一变量是损失或标签）

```powershell
# 基线
python code/train_ext.py --universe csi300 --mode retrain --loss mse --tag csi300_retrain_mse
# 改进一：IC 损失
python code/train_ext.py --universe csi300 --mode retrain --loss ic --tag csi300_retrain_ic
# 改进三：尾部排序损失
python code/train_ext.py --universe csi300 --mode retrain --loss ic_tail --tag csi300_retrain_tail
# 严格消融：去掉市场门控，从零重训
python code/train_ext.py --universe csi300 --mode retrain --loss mse --ablate gate --tag csi300_retrain_nogate
# 长持有期：20 日标签
python code/train_ext.py --universe csi300 --mode retrain --loss mse --label_days 20 --tag csi300_retrain_h20
```

每个 tag 独立产出 `data/ext/ckpt_{tag}/` 与 `data/ext/train_{tag}.log`，支持断点续跑（已完成的 epoch 会跳过）。

### D. 预测、诊断与回测

> 若已从网盘拿到 `data/ext/ckpt_*/`，可跳过步骤 C 直接从这里开始。

```powershell
# 预测（把 tag 换成上一步的名字；消融模型需同时加 --ablate gate）
python code/predict_ext.py --universe csi300 --mode retrain `
    --ckpt data/ext/ckpt_csi300_retrain_mse/csi300_retrain_mse_ep9.pkl --tag csi300_retrain_mse

# 诊断：分年度 IC、买入 30 只的尾部质量、十分层单调性、名单稳定度
python code/eval_ext.py --universe csi300 --mode retrain `
    --tags csi300_retrain_mse,csi300_retrain_ic,csi300_retrain_tail,csi300_retrain_nogate,csi300_retrain_h20

# 回测：11 组（每组独立子进程，避免 Qlib 连续回测崩溃）
python code/bt_ext_all.py --stage retrain_csi300
```

冻结外推只需把 `--mode` 换成 `frozen`、`--ckpt` 指向 2020 年前的权重，再用 `--stage frozen_csi300` 回测。

---

## 6 关键脚本说明

| 脚本 | 作用 |
|---|---|
| `build_ext.py` | 构建扩展数据集；`frozen` / `retrain` 两种切分，支持 5/10/20 日标签 |
| `train_ext.py` | 统一训练入口：`--loss` 选损失、`--label_days` 选标签、`--ablate` 做架构消融 |
| `master_ic.py` | 改进一：继承官方模型，仅重写 `loss_fn` 为 IC 相关性损失 |
| `master_rank.py` | 改进三：尾部 listwise 交叉熵（含数值自检），与基线严格单变量对照 |
| `predict_ext.py` | 加载指定权重做样本外预测，输出全区间与分年度 IC |
| `eval_ext.py` | 尾部命中率、顶层收益、十分层价差、top30 稳定度 |
| `bt_one_ext.py` | 单组 Qlib 回测，可指定成本档位与涨跌停阈值 |
| `bt_ext_all.py` | 分阶段调度回测，预测文件缺失时自动跳过 |
| `bt_one.py` / `bt_all.py` | 早期回测脚本（CSI800 与摩擦实验），保留用于复现 5.6 |
| `make_figures.py` | 由 pkl/csv 生成论文插图 |

---

## 7 主要结果

### 7.1 复现与改进（2020–2022 样本内，论文 5.1–5.5）

| 指标 | 结果 |
|---|---|
| CSI300 复现 IC / ICIR | 0.0653 / 0.4377（与作者一致） |
| CSI800 复现 IC / ICIR | 0.0385 / 0.325（低于原文约 26%，方向一致） |
| IC 损失 | IC 0.0573 → 0.0656，ICIR +22.4% |
| 换手惩罚 | top30 扣费净年化 −12.00% → **+10.41%**，换手 78% → 13% |
| 制度归因 | 交易成本约 29.8pp，涨跌停 <0.5pp |

### 7.2 最新数据检验（论文 5.9）

冻结 2020 年前权重，外推 2023-01 至 2026-09 共 894 个交易日：

| 口径 | MSE 权重 | IC 改进权重 |
|---|---|---|
| 全区间 IC | 0.0488 | 0.0564 |
| top30 扣费净年化 | −8.68% | −2.40% |
| 50/5 扣费净年化 | +7.00% | **+17.40%**（超额 11.50%，IR 1.16） |

### 7.3 全样本重训（2024-07 至 2026-09，论文 5.10）

| 模型 | test IC | top30 净年化 | 50/5 净年化 | 50/5 超额 | IR |
|---|---|---|---|---|---|
| MSE | **0.0645** | +14.59% | +22.99% | +8.44% | 0.74 |
| IC 损失 | 0.0593 | +13.50% | **+28.63%** | **+12.57%** | **1.09** |
| IC + 尾部损失 | 0.0347 | +3.38% | +14.00% | +2.12% | 0.18 |
| 20 日标签 | 0.0443 | +13.07% | +19.12% | +5.54% | 0.42 |
| 去门控（消融） | 0.0630 | +9.58% | +22.37% | +7.88% | 0.70 |

**核心结论**：IC 提升不等于净收益提升。换手率是 A 股策略净收益的第一杀手；把成本结构写进训练目标（或降低调仓频率），预测能力才能转化为可实施收益。该结论在样本内与最新样本外两个区间上方向一致。

**负结果**：尾部排序损失把命中率从 12.40% 提到 15.95%，但 IC 与扣费收益同步下降，已如实报告（论文 5.8）。

---

## 8 注意事项

1. **Qlib 连续回测会崩溃**：同一进程多次调用 `backtest()` 会触发 `0xC0000005`，必须用 `bt_one*.py` + `bt_*_all.py` 的"每组独立子进程"模式。
2. **单 seed**：全部实验 seed=0，为方向性证据，未做多 seed 显著性检验。
3. **不可交易样本**：回测用 Qlib 涨跌停约束近似，训练阶段未加入可交易 mask，属于已知局限。
4. **notebook 中的路径**：`01`–`06` 保留当时运行的环境路径，作为过程记录；流水线脚本已全部改为自动识别根目录。

---

## 9 第三方代码与许可

`code/MASTER-master/` 为 MASTER 论文作者的开源实现，**MIT License**，Copyright (c) 2025 Data Management Technology and AI。
本项目**未修改**该目录内任何文件，仅在其基础上新增以下文件：

- `master_ic.py`：IC 相关性损失（继承官方模型，仅替换损失函数）
- `master_rank.py`：尾部 listwise 排序损失（新增）
- `build_ext.py`、`train_ext.py`、`predict_ext.py`、`eval_ext.py`、`bt_one_ext.py`、`bt_ext_all.py`：扩展实验流水线（新增）
- `build_csi800.py`、`train_csi800.py`、`predict_csi800*.py`、`bt_one.py`、`bt_all.py`、`regime_slice.py`、`friction_sensitivity.py`、`make_figures.py`：CSI800 泛化与摩擦实验（新增）
- `master_dataset.py`：数据加载适配（新增）

引用：

> Li, T. et al. MASTER: Market-Guided Stock Transformer for Stock Price Forecasting. AAAI 2024.

---

## 10 常见问题

| 现象 | 原因与处理 |
|---|---|
| `FileNotFoundError: qlib_bin` | 未设置 `QLIB_DIR`，且默认路径不存在。按 4.3 设置环境变量 |
| `ModuleNotFoundError: qlib` | 未安装 `pyqlib`，执行 `pip install -r requirements.txt` |
| 回测进程异常退出 `0xC0000005` | 在单进程里循环回测，改用调度脚本 |
| 训练极慢（单 epoch 超过 1 小时） | 电脑进入睡眠/降频，检查电源计划与散热 |
| 找不到 `data/ext/panel_*.pkl` | 未执行第 5 节步骤 B 构建数据集 |
