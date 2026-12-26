# 变压器油温预测复现包

本包包含原始学生包数据、完整训练代码、最终模型权重、验证模型权重、原始训练日志和已交付 CSV。无需重新训练即可生成提交文件。

## 1. 安装依赖

原运行环境：Python 3.12、macOS ARM64、CPU 推理；NumPy 2.5.5、PyTorch 2.16.0。

在解压后的本目录中运行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows 的虚拟环境激活命令为 `.venv\Scripts\activate`。依赖安装需要网络；模型预测和训练不需要下载外部数据。

## 2. 直接复现提交文件（推荐先运行）

```bash
python predict.py --verify-reference
```

生成 `generated/submission.csv`，自动检查表头、编号、行列数和有限数值，并与 `reference/submission.csv` 比较。`identical_to_reference: true` 表示文件逐字节一致。

已在本机实际运行并确认逐字节一致，检查记录保存在 `records/reproduction_check.json`。验证分数复核记录见 `records/validation_check.json`。

也可以独立校验：

```bash
python validate_submission.py generated/submission.csv
```

教师要求只提交一个 CSV；复现包中的代码、模型和数据无需提交。

## 3. 复核验证集成绩

```bash
python evaluate.py
```

采用 `np.random.default_rng(2026).permutation(13673)` 的前 2,000 个样本作为验证集，其余用于模型选择阶段的训练。验证结果如下：

| 模型 | 验证 MAE |
| --- | ---: |
| 因果时序卷积 TCN | 0.662062 |
| 对角状态空间 SSM | 0.731620 |
| 0.8 × TCN + 0.2 × SSM | 0.654657 |

这些分数属于全量微调前的验证模型。最终模型随后使用全部 13,673 个有标签样本各微调 6 轮，因此上述数值不能作为最终模型的独立验证分数，也不是教师隐藏测试集成绩。

## 4. 从头训练

```bash
python train.py
```

训练在 `runs/from_scratch/` 中运行，保留随包附带的权重。目录已存在时，请使用新的目录，例如：

```bash
python train.py --run-dir runs/second_run
```

训练依次执行：

1. TCN 初训 18 轮，随机种子 2026，按验证 MAE 选最优权重。原运行初训最佳轮次为第 17 轮。
2. TCN 使用 MAE 再训练 25 轮，随机种子 836。
3. SSM 训练 149 轮，随机种子 930，前 79 轮用 MSE，第 80 轮起用 MAE。
4. 在验证集上按 0.1 的间隔选择集成权重；原运行选出 TCN 0.8、SSM 0.2。加载验证最优权重，用全部有标签数据各微调 6 轮，随机种子 6027，再生成预测。

新训练生成的 CSV 位于 `runs/from_scratch/outputs/submission.csv`，模型与运行记录位于该运行目录的 `work/`。也可使用新权重再次预测：

```bash
python predict.py --model-dir runs/from_scratch/work --output generated/retrained.csv
```

推理脚本从模型目录中的 `final_run.json` 读取该次训练选择的集成权重，请保留此文件与两个权重文件。

固定种子、原始数据和依赖版本可减少差异。跨硬件或依赖版本重新训练可能产生浮点数差异；新训练的验证最优轮次、权重和 MAE 也可能略有变化。已附带原始最终权重，便于核验已交付结果。

## 5. 数据处理与模型

- 输入为独立的 `(168, 6)` 样本，不拼接样本。
- 第五列模式指令在每个样本内部向前延续；首行确定初始模式。
- 构造连续变量、模式、原始指令、连续变量平方项及连续变量与模式的交互项。
- TCN 使用 24 个通道、核宽 3、膨胀率 1/2/4/8/16/32/64；SSM 使用 24 维状态和由输入控制的衰减门。
- 两个模型均提取零下标 `72:168` 的 96 个输出；即第 73 条计划对齐 `y_step_1`。
- 归一化参数仅由模型选择阶段的训练子集拟合，已随权重保存；预测后还原油温原尺度。
- 每个测试样本仅使用自己的输入。模型没有跨样本运算或 BatchNorm，也不使用测试集统计量、样本编号或外部数据作为特征。

## 6. 目录

```text
data/                      原始学生包数据及其 README
checkpoints/final/         最终权重，用于重生成已交付 CSV
checkpoints/validation/    全量微调前的验证权重
training/                  训练阶段脚本（数据目录通过环境变量传入）
records/                   原始训练日志与实验记录
reference/submission.csv  已交付 CSV，供一致性比较
predict.py                 最终模型推理入口
evaluate.py                验证集评估入口
train.py                   从头训练入口
validate_submission.py    提交格式校验
requirements.txt           运行所需的两个直接依赖
```

数据目录可以通过 `--data-dir /你的路径/学生包` 修改。

可先运行 `python verify_integrity.py` 检查压缩包内原始文件的完整性。生成的新文件不属于原始文件清单。
