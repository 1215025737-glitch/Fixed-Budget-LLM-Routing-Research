# 阶段 5 DQN 联调验收

基于 GitHub `main` 的 `44850ef`。模型与训练参数采用 v5 冻结配置。使用 Python 3.12.0、PyTorch 2.11.0+cu128 和 NVIDIA GeForce RTX 4070 Laptop GPU。

## 复现

在 v5 项目的 VS Code PowerShell 终端运行：

```powershell
Set-Location -LiteralPath 'D:\computer final\七模型DQN_冻结执行交接包_v5'
& 'D:\python\python.exe' -X utf8 -B -m unittest discover -s tests -v
& 'D:\python\python.exe' -X utf8 -B .\src\train_dqn.py --config .\config_frozen.json --seed 0 --smoke --device auto --output .\logs\dqn\smoke_seed_0_repro
```

可用 `--device cpu` 强制用 CPU。每次使用新的输出目录。阶段 5 联调使用种子 0，30 个训练回合，仅从训练集取样。每回合无放回抽取 100 题。第 25 和第 30 回合后在同一份 20 回合验证清单上用 epsilon=0 评估。

## 核对结果

| 项目 | 实测 |
| --- | --- |
| 环境步数、更新次数 | 3,000 环境步，前 1,000 步预热，从第 1,001 步开始更新，共 2,000 次 |
| 损失 | 2,000 个有限值，范围约 0.01883 至 0.27717 |
| 探索率 | 1.0 降至 0.8575 |
| 预算 | 30 个训练回合的逐题费用和回合余额逐一核对通过 |
| 测试 | 7 项新增 DQN 测试，合计 83 项通过 |
| GPU 联调耗时 | 约 10.7 秒，含训练、两次验证及 CPU 检查点加载校验 |

| 联调回合 | 验证平均累计奖励 | 平均花费 | 平均覆盖率 |
| ---: | ---: | ---: | ---: |
| 25 | 4.85 | 300.00 | 6.00% |
| 30 | 22.15 | 299.90 | 29.15% |

第 30 回合检查点按验证规则选出，平均每请求得分 0.2215。用 CPU 重新加载后，固定观测的 Q 值误差通过容差检查。再跑完整 20 个验证回合，平均奖励、费用和覆盖率复现。阶段 6 单独执行三个种子的正式训练。

## 产物

本机 `logs/dqn/smoke_seed_0/` 含 `train.jsonl`、`loss.jsonl`、`validation.jsonl`、`run.json`、`best.pt`，以及 CPU 复验输出 `validation_best_cpu/`。运行日志和模型文件可用上述命令重建。

`best.pt` 的 SHA-256 为 `f3d3acaa39d6480ce5b40fe9dbe6b0b938315c92b60a0d83af03840020ced001`。检查点保存推理权重、配置快照及哈希、训练种子、环境步数、梯度步数与验证指标。验证通过同一个公共评估器执行。训练、探索和回放采样各用独立随机流。
