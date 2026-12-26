# 数据分析方法四次实验

本仓库为《数据分析方法》课程四次实验的代码、数据与结果汇总，配套实验报告见根目录 `数据分析方法四次实验报告.docx`。四次实验依次为：Titanic 逻辑回归、Titanic KNN 与神经网络、长尾图像分类（CLIP 改进）、油温时序预测。

## 目录结构

```text
data-analysis-experiments/
├── README.md
├── requirements.txt
├── 数据分析方法四次实验报告.docx
├── exp1_titanic_logistic/            # 实验一：数据清洗 + 逻辑回归（BGD / SGD / Mini-batch）
│   ├── titanic.py
│   ├── titanic_student_train_polluted.csv
│   ├── titanic_student_test_polluted.csv
│   └── outputs/                      # 损失曲线、耗时对比与提交示例
├── exp2_titanic_knn_ann/             # 实验二：KNN 与神经网络（四种学习率）
│   ├── experiment.py
│   ├── 复现说明.txt
│   ├── titanic_*.csv
│   └── results/                      # metrics.json、loss.csv、loss_curves.png、predictions.csv 等
├── exp3_longtail_clip/               # 实验三：长尾图像分类（手工特征 / ResNet / CLIP 图文融合）
│   ├── README.txt
│   ├── requirements.txt
│   ├── work/longtail/                # improve_clip_final.py、audit_clip_candidate.py 与数据包
│   └── outputs/                      # 各版本结果、CLIP 特征与候选提交
└── exp4_oil_temperature/             # 实验四：油温时序预测（TCN + SSM 加权集成）
    ├── README.md
    ├── train.py / predict.py / evaluate.py
    ├── training/                     # train_tcn.py、continue_tcn.py、ssm_train.py、finalize_submission.py
    ├── records/                      # 训练日志、指标与一致性校验记录
    ├── checkpoints/                  # 验证与最终模型权重
    ├── data/                         # 数据说明与 sample_submission（大数组未入库，见下）
    └── reference/submission.csv      # 最终提交文件
```

## 各实验要点

| 实验 | 方法 | 关键结果 |
| --- | --- | --- |
| 实验一 | 污染数据清洗 + 逻辑回归；对比 BGD、SGD、Mini-batch | 验证集准确率 BGD 84.27%（75/89，0.13 s）、SGD 83.15%（18.78 s）、Mini-batch 84.27%（0.77 s） |
| 实验二 | KNN（k=3/5/7/11）；神经网络（学习率 0.1/0.01/0.001/0.0001） | KNN 最优 k=7 为 80.72%；神经网络最优学习率 0.01 为 80.94%（361/446） |
| 实验三 | 手工特征、ResNet18/50、CLIP 文本匹配与图像特征、图文等权融合 | 已提交图文等权融合 CV Macro-F1 0.6836、留出 Macro-F1 0.5948、留出准确率 72.63%；平台反馈约 0.58 |
| 实验四 | TCN 初训 → MAE 精调 → SSM 单模型 → 0.8 TCN + 0.2 SSM 集成 | 验证集 MAE：0.682608 → 0.662062 → 0.731620 → 0.654657（集成最优） |

实验三另保留“类别数量约束”再改进候选及审计文件（`exp3_longtail_clip/outputs/长尾图像分类_CLIP再改进/`）。该候选本地不同划分的评价结论不一致，未上传平台，平台成绩仍以原融合提交为准，详见该目录下 `比较结果与复现说明.txt`。

## 运行环境

- Python 3.12
- 根目录 `requirements.txt` 列出四次实验所需的主要依赖；实验三、实验四各自目录下另有锁定版本的 `requirements.txt`。
- 实验三脚本基于缓存的 CLIP 特征重新训练分类器，不需要重新下载 CLIP 权重；如需从原图重新提取特征，需安装官方 ViT-B/32 权重。
- 实验四 `records/environment.json` 记录了实际运行环境（numpy 2.5.5、torch 2.16.0，macOS arm64）。

## 复现方式

在仓库根目录或对应实验目录下执行：

```bash
# 实验一
python exp1_titanic_logistic/titanic.py

# 实验二
python exp2_titanic_knn_ann/experiment.py

# 实验三（在 exp3_longtail_clip 目录下）
cd exp3_longtail_clip
python -m pip install -r requirements.txt
python work/longtail/improve_clip_final.py
python work/longtail/audit_clip_candidate.py

# 实验四（在 exp4_oil_temperature 目录下，先按 data/README.txt 放置数据）
cd exp4_oil_temperature
python -m pip install -r requirements.txt
python train.py
python evaluate.py
python predict.py
```

说明：

1. 实验一、实验二的脚本默认从脚本所在目录读取数据，请在对应实验目录内运行，或按脚本内路径调整。
2. 实验四课程提供的三个数组文件体积较大（`train_x.npy` 约 53 MB、`test_x.npy` 约 13 MB、`train_y.npy` 约 5 MB），未纳入仓库；请按 `exp4_oil_temperature/data/README.txt` 的说明放置到 `data/` 目录。其余代码、记录、模型权重与提交文件均已完整保留，可直接用于推理与校验。
3. 实验三的数据包 `work/longtail/student_package/` 与实验一、二的课程数据均随仓库提供。

## 备注

- 所有指标均来自仓库内记录文件或实验报告，未对平台分数作任何推测或补写。
- 实验三平台原始成绩约 0.58 为平台反馈值，本地留出 Macro-F1 0.5948 为本地评价，两者口径不同，不直接等同。
