# DVCLR-DGA: Dual-View Candidate Label Recovery for Transformer Dissolved Gas Analysis under Unreliable Partial-Label Supervision
# 不可靠偏标记监督下变压器油中溶解气体分析的双视图候选标签恢复

## 论文研究什么

多源油中溶解气体分析（DGA）诊断规则可为变压器故障诊断自动构建候选标签集，但规则共同误判会导致真实故障类别遗漏，使传统偏标记学习（PLL）的候选集内消歧失效。本文提出 **DVCLR-DGA** 框架：

1. **双视图结构建模**：分别用绝对浓度和相对组成构建互近邻图；
2. **目标折弱标签屏蔽的标签传播**：从参考折伪锚点传播类别证据；
3. **跨视图一致性增补**：选择性把候选外类别加入候选集。

首个面向 DGA 偏标记故障诊断中真实标签遗漏问题的候选标签恢复框架，为突破传统偏标记学习的真实标签覆盖假设及实现低标注成本的变压器智能故障诊断提供了新的研究思路。恢复后的候选集在九个下游偏标记学习器上评估，不修改学习器本身的训练目标。

## 数据集

基于 DGA-2000 数据集（2321 条七类记录），按是否覆盖真实标签分层划分为两个任务：

| 目录 | 含义 |
|---|---|
| `data/全部数据集/` | **DGA-U**：全部记录，真实标签遗漏率 23.05%（UPLL 设定） |
| `data/保留真实标签/` | **DGA-P**：仅保留真实标签被候选集覆盖的记录（PLL 设定） |

每个目录含 `train / val / test` 三个 CSV，类别为 ND、PD、D1、D2、T1、T2、T3。

## 实验环境

- Windows / Python 3.11
- PyTorch（自动检测 CUDA GPU，无 GPU 时用 CPU）
- 依赖：`numpy`、`scikit-learn`、`matplotlib`、`pandas`

```powershell
pip install numpy scikit-learn matplotlib pandas torch
```

## 代码结构

| 文件 | 作用 |
|---|---|
| `partial_label_learning/` | 九个偏标记学习器（PLKNN、PRODEN、VALEN、CAVL、PiCO、POP、CroSEL、CEL、ViPLL） |
| `partial_label_learning/methods/dvclr_recovery.py` | **DVCLR 候选标签恢复核心算法**（双视图、标签传播、跨视图增补） |
| `run_dga.py` | 基线运行入口 |
| `run_paper.py` | 论文 3.5 对比实验入口 |
| `run_dvclr_search.py` | 超参数敏感性实验入口 |
| `plot_search.py` | 从结果 JSON 绘制超参数图 |
| `paper_plots.py` | 绘制论文图表 |

## 运行实验

### 1. 对比实验（测试集）

```powershell
python -u .\run_paper.py --section 3.5 --dataset both --epochs 3000 --output .\results\paper_final --seeds 42 52 62 72 82
```

输出：`results/paper_final/table3_comparison.csv`

### 2. 消融实验（测试集）

以 ViPLL 为基线，对比六种变体：baseline、仅浓度视图（Conc. only）、仅组成视图（Comp. only）、去掉目标折屏蔽（w/o fold masking）、去掉跨视图门控（w/o cross-view gate）、完整 DVCLR。每个变体跑 5 个种子，两数据集。

```powershell
python -u .\run_paper.py --section 3.6 --dataset both --epochs 3000 --output .\results\paper_final --seeds 42 52 62 72 82
```

输出：`results/paper_final/table4_ablation.csv`

### 3. 超参数敏感性实验（测试集）

```powershell
python -u .\run_dvclr_search.py --output . --epochs 3000 --seed 42
```

输出：`results/figures/` 下的 `k_nine_methods.png`、`F_nine_methods.png`、9 张 `tau_anchor_DGA-U_*.png`


## 结果文件说明

| 文件 | 内容 |
|---|---|
| `results/paper_final/table3_comparison.csv` | 对比实验最终表格（均值±标准差） |
| `results/paper_final/table4_ablation.csv` | 消融实验最终表格（纯均值） |
| `results/paper_final/3.5/results.csv` | 对比实验逐次结果 |
| `results/paper_final/3.6/results.csv` | 消融实验逐次结果 |
| `results/paper_final/3.5/figures/figure3_recovery_quality.png` | 候选标签恢复质量图 |
| `results/figures/k_nine_methods.png` | 近邻数 k 敏感性（九方法折线） |
| `results/figures/F_nine_methods.png` | 内部折数 F 敏感性（九方法折线） |
| `results/figures/tau_anchor_DGA-U_*.png` | 类别支持阈值 τₛ 敏感性（九张热力图） |
| `results.json` | 超参数实验逐次原始结果（含混淆矩阵） |

## 关键超参数（敏感性分析推荐值）

- 近邻数 **k = 9**
- 内部折数 **F = 17**
- 类别支持阈值 **τₛ = 0.43**
- 重启系数 α = 0.2，锚点阈值 τₐ = 0.8，增补上限 m = 1，领先间隔 τΔ = 0.2
