# B 的十维 DQN 调参与测试复现包

给 A 核对这次的 B 实验。先在固定验证集上比较 7 组预算预留 DQN 训练配置，每组 3 个种子，每个种子 500 回合。纯 DQN 选中 c00，验证均分 0.6320。再用同一验证集比较 5 个 Q 值混合权重，选中 0.06，验证均分 0.6637。选择记录先冻结，然后在已使用过的 v5 测试清单上统一评分。

| 方法 | 测试均分 | 覆盖率 | 平均花费 |
| --- | ---: | ---: | ---: |
| 长度预算规则＋DQN Q 值 | **0.6493** | 100% | 299.48 |
| 长度预算规则 | 0.6480 | 100% | 299.65 |
| 文本预算规则 | 0.6200 | 100% | 300.00 |
| 预算预留纯 DQN | 0.6155 | 100% | 292.57 |

混合策略使用 B 的三份预算预留十维 DQN 权重。按长度预测概率减去 0.1 倍成本，再加 0.06 倍归一化 Q 值来排序。测试领先长度规则 0.133 个百分点，按回合配对的区间跨零。这一排名来自复用测试。

- 完整说明见 [调参与测试报告](text_routing_tuned_test/调参与测试报告.md)。
- 验证候选见 text_routing_tuned_test 下的 validation_candidates.csv 和 validation_guided_candidates.csv，冻结记录是 frozen_selection.json。
- recorded_test 里有 16 种方法的总表、逐回合结果和 56,000 条决策。种子权重和训练记录分布在两个实验目录的 runs 中，c00 在 text_routing_reserve_dev。
- input_bundle 含训练和验证输入、预测与运行代码。v5_reference 提供测试记录、固定清单和原基准权重。handoff_manifest.json 记录包内文件的 SHA-256。

## 用 B 的冻结权重复跑

解压到新目录，并在该目录打开 PowerShell。B 的版本为 Python 3.12.0、PyTorch 2.11.0+cu128、NumPy 1.26.4、scikit-learn 1.6.1、joblib 1.4.2。评估走 CPU 单线程。使用已有 PyTorch 的 Python，执行以下命令。

```powershell
python -X utf8 -B verify_handoff.py
python -X utf8 -B .\text_routing_tuned_test\score_search.py test --package .\input_bundle --repo .\v5_reference
python -X utf8 -B verify_handoff.py --compare
```

新结果写到 text_routing_tuned_test/test。第二次运行可从新解压目录开始。核对脚本会比较排名、各回合成绩、逐题动作以及预测文件。环境差异导致的结果可保留复跑目录供双方对照。

如果要从头训练，c00 的入口是 text_routing_reserve_dev/train_reserve_prediction_dqn.py，其余候选的入口是 text_routing_tuned_test/train_candidate.py。两个入口均接受 --package、--seed、--output，后者还需要 --candidate。现有 runs 保留原日志，重训选择另一个输出目录。冻结测试复跑直接使用包里的特征文件和原权重。

