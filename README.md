# 项目四 《 医疗图像分类的校准与选择性预测》

  本项目使用 PneumoniaMNIST 和同一小型 CNN，对比交叉熵、Focal Loss 与 BSCE-GRA 课程实现，并评估温度缩放对概率校准和选择性预测的影响。官方验证集按种子分层拆分为模型选择集和校准集，测试集用于最终评估。

  操作步骤、源码核查和验收清单见 [实操与结果解读.md](docs/实操与结果解读.md)，文件位于项目根目录的 `docs/` 下。

## 项目结构

以下路径均相对于 `project4(1)/`：

| 路径                                                           | 用途                                     |
| ------------------------------------------------------------ | -------------------------------------- |
| [requirements.txt](requirements.txt)                         | 安装环境所需的 Python 依赖                      |
| [.gitignore](.gitignore)                                     | 排除本地数据、虚拟环境、模型权重和冒烟复跑输出等               |
| [src/data.py](src/data.py)                                   | 读取 NPZ、构建数据加载器、拆分模型选择集和校准集             |
| [src/models.py](src/models.py)                               | 定义图像分类用的 SmallCNN                      |
| [src/losses.py](src/losses.py)                               | 构建交叉熵、Focal Loss 和 BSCE-GRA 课程版损失      |
| [src/engine.py](src/engine.py)                               | 设置设备和随机种子，执行训练、早停、预测和温度拟合              |
| [src/metrics.py](src/metrics.py)                             | 计算分类、校准和风险–覆盖率指标                       |
| [scripts/check_data.py](scripts/check_data.py)               | 检查数据文件、图像尺寸和标签计数                       |
| [scripts/train_experiments.py](scripts/train_experiments.py) | 运行实验并保存模型、预测、指标和基础图表                   |
| [scripts/analyze_results.py](scripts/analyze_results.py)     | 复核已有预测，生成校准对照图和高置信度误判样本图               |
| [configs/default.json](configs/default.json)                 | 28×28 主实验配置                            |
| [configs/64.json](configs/64.json)                           | 64×64 主实验配置                            |
| [configs/64_gamma0.json](configs/64_gamma0.json)             | 64×64 BSCE-GRA 权重消融配置                  |
| [configs/smoke.json](configs/smoke.json)                     | 28×28 冒烟测试配置                           |
| [tests/test_core.py](tests/test_core.py)                     | 检查数据形状、损失梯度和指标计算                       |
| `data/raw/`                                                  | 保存本地 28×28 与 64×64 PneumoniaMNIST NPZ  |
| `docs/实操与结果解读.md`                                            | 实验复核、结果解读、报告与答辩验收                      |
| [references/](references/)                                   | MedMNIST 和 BSCE-GRA 论文 PDF、官方代码归档及来源说明 |
| [results/](results/)                                         | 按实验保存指标、预测、图表和历史记录，详见[查看结果](#查看结果)     |

## 环境与数据

在项目根目录执行以下命令。已有虚拟环境时，激活后即可继续。训练脚本按 MPS、CUDA、CPU 的顺序选择可用设备。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

两份数据均来自 MedMNIST。已有 NPZ 时，按下表将文件放入对应位置。首次获取数据时，可执行下方下载命令。

| 分辨率   | 文件                               | 用途               |
| ----- | -------------------------------- | ---------------- |
| 28×28 | `data/raw/pneumoniamnist.npz`    | 28×28 实验、冒烟测试    |
| 64×64 | `data/raw/pneumoniamnist_64.npz` | 64×64 主实验、梯度权重消融 |

```bash
mkdir -p data/raw
python -m pip install medmnist
python -c "from medmnist import PneumoniaMNIST; PneumoniaMNIST(split='train', size=28, root='data/raw', download=True); PneumoniaMNIST(split='train', size=64, root='data/raw', download=True)"
```

## 运行实验

先检查 64×64 数据并运行单元测试。冒烟测试使用 28×28 数据，仅训练 CE、seed 1 和 2 轮。

```bash
python scripts/check_data.py --data data/raw/pneumoniamnist_64.npz
python -m unittest discover -s tests -v
python scripts/train_experiments.py --config configs/smoke.json --methods ce --seeds 1 --epochs 2
```

复现 64×64 主实验、权重消融与图表。主实验默认运行三种方法，每种使用种子 1、2、3。消融固定 BSCE-GRA 的 `gamma=0`，与主实验中的 `gamma=1` 按种子配对。

```bash
python scripts/train_experiments.py --config configs/64.json
python scripts/train_experiments.py --config configs/64_gamma0.json --methods bsce_gra
python scripts/analyze_results.py --results results/main_64 --data data/raw/pneumoniamnist_64.npz
```

复现 28×28 实验时使用 `python scripts/train_experiments.py --config configs/default.json`，再运行 `python scripts/analyze_results.py`。分析脚本需要完整的三方法、三种子预测。重跑训练会覆盖对应目录里的同名结果文件。

## 查看结果

| 实验         | 输出位置                                                       | 指标记录数 |
| ---------- | ---------------------------------------------------------- | -----:|
| 64×64 主实验  | [results/main_64/](results/main_64/)                       | 18    |
| 64×64 权重消融 | [results/ablation_64_gamma0/](results/ablation_64_gamma0/) | 6     |
| 28×28 主实验  | [results/main_28/](results/main_28/)                       | 18    |
| 冒烟复跑       | `results/smoke_replay/`                                    | 2     |

每组方法和种子各有一条原始结果和一条温度缩放结果。各实验目录中的文件按以下用途组织。

| 文件或子目录                  | 内容                     |
| ----------------------- | ---------------------- |
| `summary_mean_std.csv`  | 各方法跨种子的均值和标准差          |
| `raw/all_metrics.csv`   | 各方法、种子和校准状态的指标汇总       |
| `raw/metrics_*.json`    | 单次评估的指标、混淆矩阵和可靠性分箱     |
| `raw/predictions_*.csv` | 逐样本标签、预测概率和置信度         |
| `raw/history_*.csv`     | 逐轮训练损失与验证集交叉熵          |
| `data_inspection.json`  | 输入数据的形状和类型             |
| `figures/`              | 训练脚本生成的原始可靠性图和风险–覆盖率曲线 |
| `analysis/`             | 主实验复核生成的校准前后对照图及误判样本   |
| `checkpoints/`          | 本地保存的最佳验证交叉熵模型权重       |
| `train_log.txt`         | 现有 64×64 主实验和消融的终端记录   |

历史记录包括[温度拟合审计前的实验](results/archive/before_temperature_audit/)和[首次冒烟测试](results/archive/smoke_test/)。
