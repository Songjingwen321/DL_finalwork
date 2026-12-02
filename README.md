# 项目4：医疗图像分类的校准与选择性预测（PneumoniaMNIST）



> 本项目使用MedMNIST下的数据文件pneumoniamnist.npz。
>
> ![image-20261202194455001](/Users/sjw/Library/Application Support/typora-user-images/image-20261202194455001.png)

## 1. 目录结构

```text
project/
├── README.md
├── requirements.txt
├── configs/default.json
├── data/pneumoniamnist.npz
├── paper/                         # 指导书提供的论文 PDF
├── src/
│   ├── data.py                    # NPZ 读取、划分与 DataLoader
│   ├── models.py                  # 小型 CNN
│   ├── losses.py                  # CE / Focal / BSCE-GRA 风格损失
│   ├── engine.py                  # 训练、预测、温度拟合、随机种子
│   └── metrics.py                 # AUROC、ECE、Brier、AURC 等
├── scripts/
│   ├── check_data.py
│   └── train_experiments.py
├── tests/test_core.py
└── results/                       # 运行时生成，不预置虚构结果
```

## 2. 环境搭建（Mac / Apple Silicon）

在终端进入解压后的 `project` 目录：

```bash
cd project
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

  建议 Python 3.11。Apple Silicon 上 PyTorch 可优先尝试 MPS；脚本按 MPS、CUDA、CPU 顺序自动选择设备。若安装时 PyTorch/torchvision 版本冲突，可先执行 `python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"` 检查，再按 PyTorch 官方 macOS 安装说明安装兼容版本。课程原指导书给出的 CUDA 版本是 NVIDIA 环境参考，Apple Silicon 使用 MPS，不需要 CUDA。

## 3. 第一步：检查pneumoniamnist数据集

```bash
python scripts/check_data.py --data data/pneumoniamnist.npz
```

   这个脚本用于检查数据文件是否可读取、训练集/验证集/测试集的图像形状、标签分布等。根据之前检查过的数据集，原始数据应包含：

| 数据集 | 图像数量 | 图像尺寸 |
| ------ | -------- | -------- |
| 训练集 | 4708     | 28×28    |
| 验证集 | 524      | 28×28    |
| 测试集 | 624      | 28×28    |

<img src="/Users/sjw/Library/Application Support/typora-user-images/image-20261105142841973.png" alt="image-20261105142841973" style="zoom: 33%;" />

  标签只有 0 和 1，说明这是一个二分类任务。数据像素的取值范围是 0～255，符合常见的 8 位灰度图像数据形式。

  另外，数据存在明显的类别不平衡：

​      训练集：类别 0 有 1214 张，类别 1 有 3494 张。

​      验证集：类别 0 有 135 张，类别 1 有 389 张。

​      测试集：类别 0 有 234 张，类别 1 有 390 张。

  如果类别 0 对应正常影像、类别 1 对应肺炎影像，那么肺炎样本在训练集中占多数。因此，模型即使偏向预测类别 1，也可能获得看起来不错的准确率，却漏掉对正常影像的正确识别。这也是为什么我们不能只看准确率，还需要看混淆矩阵、宏平均 F1 和其他指标。

  数据检查不训练模型，所以不会产生准确率、AUC 等模型性能结果。它只回答一个问题：数据能不能被正确读取和使用？

## 4. 第二步：运行单元测试

```bash
python -m unittest discover -s tests -v
```

   这个命令会测试数据加载、损失函数和评价指标等基础功能。正常情况下应看到测试通过的信息，例如 OK。

![img](file:////Users/sjw/Library/Containers/com.kingsoft.wpsoffice.mac/Data/tmp/wps-sjw/ksohtml//wps1.jpg) 

## 5. 第三步：先用少量 epoch 做烟雾测试

```bash
python scripts/train_experiments.py --methods ce --seeds 1 --epochs 2
```

   这次运行只训练 CE（交叉熵）方法，随机种子1和 2 个 epoch，用来确认完整训练流程是否能运行，包括：数据加载和批次训练；Apple MPS 设备选择；验证集评估；温度缩放校准；测试集指标计算；实验文件保存。

![img](file:////Users/sjw/Library/Containers/com.kingsoft.wpsoffice.mac/Data/tmp/wps-sjw/ksohtml//wps2.jpg)

​    一个 epoch 指模型将训练集中的全部样本大致学习一遍。训练集有 4708 张图像,由于采用批次训练，模型会把这些图像分成多个小批次，逐批计算预测误差，并通过反向传播更新参数。本次只训练了 2 个 epoch，所以只是一次小规模试运行，不是完整的正式实验。

​    训练损失从 0.3200 降至 0.1879，验证损失从 0.2870 降至 0.1553，说明在这两个 epoch 内，模型的训练目标和验证集损失都在下降。这是一个正常的运行信号。但只有两个 epoch，不能据此判断模型已经充分训练，也不能证明模型泛化能力良好。

   流程测试最重要的意义是：我们已经确认整个训练流程可以运行，且能够生成后续实验需要的文件。

结果保存在./results_smoke_test文件夹中

<img src="file:////Users/sjw/Library/Containers/com.kingsoft.wpsoffice.mac/Data/tmp/wps-sjw/ksohtml//wps3.jpg" alt="img" style="zoom:33%;" /> 

<img src="file:////Users/sjw/Library/Containers/com.kingsoft.wpsoffice.mac/Data/tmp/wps-sjw/ksohtml//wps4.jpg" alt="img" style="zoom:33%;" /> 

<img src="file:////Users/sjw/Library/Containers/com.kingsoft.wpsoffice.mac/Data/tmp/wps-sjw/ksohtml//wps5.jpg" alt="img" style="zoom:33%;" /> 



## 6. 第四步：课程主实验

运行三种损失函数的正式实验

```bash
python scripts/train_experiments.py --methods ce focal bsce_gra
```

   根据项目配置，这个命令会使用配置文件中的随机种子、训练轮数和其他超参数。当前配置默认包含 3 个随机种子、最多 15 个 epoch，并采用验证集损失进行早停控制。

这次会依次运行：

| ***\*方法\**** | ***\*含义\****             | ***\*实验目的\****       |
| -------------- | -------------------------- | ------------------------ |
| CE             | 交叉熵损失                 | 作为基线模型             |
| Focal          | Focal Loss                 | 比较对困难样本的关注方式 |
| BSCE-GRA       | 项目中的 BSCE-GRA 风格损失 | 比较另一种损失加权策略   |

all_metrics.csv：记录各方法、各随机种子以及校准前后的具体指标。

summary_mean_std.csv：汇总不同随机种子的均值和标准差，便于比较不同方法的平均表现和稳定性。

<img src="file:////Users/sjw/Library/Containers/com.kingsoft.wpsoffice.mac/Data/tmp/wps-sjw/ksohtml//wps6.jpg" alt="img" style="zoom: 33%;" /> 

也可显式指定种子和训练轮数：

```bash
python scripts/train_experiments.py --methods ce focal bsce_gra --seeds 1 2 3 --epochs 15
```

## 7. 数据划分与防止泄漏

- 训练集：用于模型参数更新。
- 官方验证集：脚本按随机种子和分层抽样切成两部分；一半用于早停/模型选择，另一半作为独立校准集拟合温度参数。
- 测试集：只在模型选择与温度拟合结束后评估；不用于早停、温度拟合或阈值选择。
- 当前脚本在测试集上评估温度缩放前后指标，是对同一最终测试集的配对评估，不以测试结果反向调参。测试指标应谨慎解读，不应据此重新选择超参数。

## 8. 方法说明

### CE

标准交叉熵基线：`CrossEntropy(logits, y)`。

### Focal Loss

`FL = -(1-p_t)^gamma log(p_t)`，默认 `gamma=2`，用来降低易分类样本对损失的相对贡献。

### BSCE-GRA 风格方法

官方仓库 `Losses/brier_score.py` 的 `BSCELossGra` 对真实类别概率与预测概率的差异范数进行幂变换，并将其作为交叉熵梯度权重，权重在 `torch.no_grad()` 中计算。此项目实现了可在 macOS/MPS 运行的课程版：

`w_i = ||one_hot(y_i) - softmax(z_i)||_p^gamma`

`L = mean(stopgrad(w_i) * CE_i)`

请注意：官方实现默认 `size_average=False`（求和），而本课程实现使用 batch 均值以便与 PyTorch 常见训练流程匹配；这属于实现设置差异，需在报告中披露。请将其描述为“基于官方 BSCELossGra 梯度加权思想的课程实现”，除非你逐项核对官方仓库配置与论文设定，不要声称逐字节复现了作者全部实验。

### 温度缩放

只使用校准集 logits 与标签，拟合一个正标量 `T`，然后使用 `softmax(logits/T)`。测试集不参与拟合。

### 指标与图表

输出 Accuracy、Macro-F1、AUROC、NLL、Brier Score、ECE（默认 15 bins）、AURC、80/90/100% 覆盖率风险、混淆矩阵、可靠性图、Risk–Coverage 曲线、训练时间和逐样本预测。

## 9. 结果文件在哪里

训练结束后检查：

- `results/raw/all_metrics.csv`：逐方法、逐种子、校准前后指标。
- `results/summary_mean_std.csv`：各方法均值与标准差汇总。
- `results/raw/history_*.csv`：每轮训练与验证损失。
- `results/raw/predictions_*.csv`：逐测试样本预测。
- `results/raw/metrics_*.json`：指标、混淆矩阵、可靠性分箱。
- `results/checkpoints/*.pt`：最佳验证 CE checkpoint。
- `results/figures/`：可靠性图与 Risk–Coverage 曲线。

如果训练中断，检查终端错误和已保存的文件。当前版本保存最佳模型权重，但不实现完整优化器状态的断点续训；如果课程最终提交要求严格恢复训练，应继续增加 optimizer/scheduler/RNG 状态保存。

## 10. 建议完成的消融、效率和误差分析

指导书最低要求：至少一项消融、一项效率统计、一项误差或失败分析。建议：

1. **消融**：对 BSCE-GRA 风格方法比较 `bsce_gamma=0` 与 `bsce_gamma=1`，其余设置不变；修改配置后分别运行并保存配置副本。`gamma=0` 时权重为 1，理论上接近 CE（数值和 reduction 细节仍需核验）。
2. **效率**：比较各方法每个 seed 的 `train_seconds`，也可用参数量和单批推理延迟作为补充。脚本中的训练时间不包含所有启动/安装成本。
3. **误差分析**：使用 `predictions_*.csv` 找出高置信度错误（`confidence` 高但 `predicted_label != true_label`），结合图像质量与类别分布做定性分析。不要写未经检查的失败案例。
4. 预算允许时，至少 3 个种子；报告均值和标准差，不只挑最好种子。

## 11. 官方参考代码与论文

- 官方仓库：<https://github.com/Jinxu-Lin/BSCE-GRA>
- 主论文：Lin et al., *Uncertainty Weighted Gradients for Model Calibration*, CVPR 2025（课程所附 PDF）。
- 数据基准：Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data, 2023（课程所附 PDF）。

本项目针对课程给定 PneumoniaMNIST 数据与 Mac 设备进行适配，不代表完整复现论文所有数据集、骨干网络、训练轮数或论文报告数值。

