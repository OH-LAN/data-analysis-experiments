CLIP图文融合 再改进候选

本文件未上传平台。原平台58%对应提交文件保持不变。
选中：40% CLIP图像特征逻辑回归概率 + 60% CLIP文本匹配概率。
用匈牙利分配算法在全部测试图上联合分配类别，使每类数量与训练集一致。
依据：教师PPT明确给出测试/训练类别比例相同，两者均378张。
在验证中，只由训练折频数估计验证配额，没有用验证标签计算配额。

                           原图文融合       本候选
原开发集重复三折 F1          0.6836          0.7224
额外两组划分的六折平均 F1     0.6846          0.7011
原95张固定留出 F1            0.5948          0.5648
以上均为本地Macro-F1。新候选的平台分数未知。
额外划分种子31415、27182，仅复查冻结候选，未用于重新选参数。
原95张留出已被多次查看。新增验证与历史训练样本也重叠，不是新的盲测。
本地证据并不一致，不能把72.24%视为平台成绩或保证。
这轮比较了28组配置，均不读取教师测试标签。
与原平台58%对应的融合CSV相比，候选改变26张预测。

文件说明
submission_CLIP改进候选.csv：待评估候选，含378行预测。
results.json / cv_search.csv：全部配置和指标。
additional_split_audit.csv：新增划分复查结果。
holdout_predictions.csv：原留出集的新旧预测。
development_oof.csv：选中配置的开发集折外预测。
prediction_scores.npz：联合分配前的预测分数和已知类别数量。
classifiers.joblib：保存的全量训练分类器。

复现包目录保留原脚本所需的相对路径。解压后在包的根目录执行：
python -m pip install -r requirements.txt
python work/longtail/improve_clip_final.py
python work/longtail/audit_clip_candidate.py
重新运行会写入outputs/长尾图像分类_CLIP再改进。
以上利用缓存的CLIP特征重新训练分类器，不需要下载CLIP权重。
重新从原图提取CLIP特征需要官方ViT-B/32模型，本包没有包含该大型权重文件。

本包不包含新报告。使用平台最后一次提交前，应保留原文件与平台成绩记录。
