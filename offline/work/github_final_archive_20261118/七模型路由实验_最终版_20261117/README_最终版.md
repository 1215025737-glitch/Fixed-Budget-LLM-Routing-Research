# 七模型预算路由实验：最终归档版

版本：final-20261117。用于双方交接、保存结果和复现实验。先看 results/最终结果报告.md。

本包包含 17 种方法、三种子权重与训练日志、训练/验证/测试数据、OOF 预测、完整训练集预测器、冻结清单、验证调参表、逐题测试记录及 A/B 复现证据。无需下载七个大模型；这是用已有七模型分数进行奖励结算的离线模拟。

当前第一名为长度预算规则＋DQN，测试均分 0.649333；长度规则为 0.648000，文本预算规则＋DQN 为 0.626167。纯预算预留十维 DQN 为 0.615500。全部三个种子均保留。

测试集此前已使用，本版是探索性复用测试的最终归档。第一名领先长度规则的区间包含零；本版不声称显著领先。归档不会修改早期协议、时间戳或补充实验的先后顺序。

## VS Code 中怎么用

将 ZIP 完整解压到一个新目录，用 VS Code 打开该目录，打开 PowerShell 终端，选择装有 PyTorch 的 Python。无需 Anaconda，也无需重新安装现有 PyTorch。以下命令在能看到本 README 的目录执行：

```powershell
python -X utf8 -B verify_final.py
python -X utf8 -B verify_final.py --reproduce
```

第一条用标准库核对全部冻结文件、排名来源和双方复现记录。第二条重新计算 17 种方法：先用冻结配置和权重重算原 16 种，再在验证集重复补充方法的五候选选择并测试。选择值必须等于归档值；没有新增调参或选择测试最优种子。

复跑执行 CPU 单线程，不会重新训练。原 16 种输出在 text_routing_tuned_test/test；补充输出在 reproduction_outputs/text_guided；核对结果在 reproduction_outputs/reproduction_report.json。对比的是得分、成本、覆盖率及逐题动作；机器路径、环境和生成时间等元数据可不同。重复完整复跑请重新解压到新目录，避免覆盖已有证据。

参考环境：Python 3.12.0、PyTorch 2.11.0+cu128、NumPy 1.26.4、SciPy 1.15.2、scikit-learn 1.6.1、joblib 1.4.2。最终十维训练和本次冻结评估均使用 CPU 单线程；早期三维实验使用过 GPU。A 的固定权重评估也已在另一 Python/PyTorch 环境核对一致。查看 environment_reference.json 和各 run.json。requirements_reference.txt 记录核心版本，已有环境可先直接运行。

## 文件在哪里

| 路径 | 内容 |
| --- | --- |
| results | 17 方法完整排名 CSV、JSON 和中文报告 |
| 方法与实验说明.md | 数据、动作、模型选择、训练和调参过程 |
| input_bundle | 训练/验证原始题目、七维预测、训练代码、预测器代码与三折划分 |
| v5_reference | 测试题、固定测试清单、原三维 DQN 权重与静态基准配置 |
| text_routing_reserve_dev/runs/seed_0 至 seed_2 | 最终 c00 十维 DQN 的三份 best.pt、配置、训练/损失/验证记录 |
| text_routing_tuned_test | 七组训练候选、验证表、冻结选择、长度特征和完整训练集预测器 |
| text_routing_tuned_test/recorded_test | 原 16 方法的 56,000 条逐题决策和统一评估结果 |
| text_guided_supplement | A 的原补充脚本、B 复现结果和 6,000 条决策 |
| reproduction_evidence | A 原始回传文件、跨环境训练比较和早期分歧诊断 |
| development_history | 无预留十维 DQN 的三种子训练及验证历史 |
| source_reference/v5 | 原代码、测试、协议、静态混合全部 71 候选和原三维训练记录 |
| final_manifest.json | 本归档文件大小与 SHA-256 清单 |
| handoff_manifest.json | 上一版交接包原始校验清单，原样保留 |

原始文档里的“16 种方法”描述当时的实验；本版增加补充方法后的总表以 results 为准。source_reference 是历史证据，实际复跑以本 README 和 verify_final.py 为入口。部分历史包名日期沿用 A 提供的名称，本归档版本日期按 B 本地 2026-11-17 记录。

## 如需从头训练

从头训练与加载已有权重评分是两件独立的事。当前最终结果使用 B 已有三种子权重；重训结果请写新目录，保留原证据。

```powershell
python -X utf8 -B .\text_routing_reserve_dev\train_reserve_prediction_dqn.py --package .\input_bundle --seed 0 --output .\new_training\seed_0
python -X utf8 -B .\text_routing_reserve_dev\train_reserve_prediction_dqn.py --package .\input_bundle --seed 1 --output .\new_training\seed_1
python -X utf8 -B .\text_routing_reserve_dev\train_reserve_prediction_dqn.py --package .\input_bundle --seed 2 --output .\new_training\seed_2
```

每种子训练 500 回合，25 回合验证一次，各选自己的最佳检查点。其余训练候选通过 text_routing_tuned_test/train_candidate.py 的 --candidate c01 到 c06 重训。跨 Python/PyTorch 环境曾出现训练轨迹差异，不能承诺从头训练的权重逐字节一致；加载归档权重的复现证据已保存。
