# 阶段 6 DQN 正式训练验收

训练使用 v5 冻结配置和 Git 提交 `66837a1` 的 DQN 实现。三次运行均使用 RTX 4070 Laptop GPU、Python 3.12.0 和 PyTorch 2.11.0+cu128。

每个种子独立训练 500 回合，共 50,000 个环境步和 49,000 次参数更新。每 25 回合使用 epsilon=0 跑同一份 20 回合验证清单。每个种子按平均累计奖励最高、平均花费最低、训练步数最早的顺序选出自己的检查点。

## 验证集选模结果

| 种子 | 最佳回合 | 每请求得分 | 每回合平均花费 | 平均覆盖率 | 训练及校验耗时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 225 | 0.5815 | 276.57 | 100.00% | 152.0 秒 |
| 1 | 100 | 0.5615 | 299.30 | 95.55% | 151.3 秒 |
| 2 | 375 | 0.5925 | 284.48 | 88.20% | 291.5 秒 |

三个种子的最佳验证检查点平均每请求得分为 0.57850，跨种子样本标准差为 0.01572。

三次训练共 150,000 个环境步、147,000 次参数更新。逐回合核对了题数、回答与跳过计数、余额和费用。更新损失全部为有限值。独立重算每次验证的均值和选优顺序，通过权重文件核对三个种子和训练步数。每个检查点均用 CPU 重新载入，并逐回合复现 20 个验证回合的累计奖励、费用和覆盖率。

## 文件与复现

- `artifacts/stage6/validation_summary.csv` 包含每个种子的 20 个验证时点，共 60 行。
- `artifacts/stage6/selected_checkpoints.json` 记录三个权重的实际 SHA-256、最佳验证指标、运行耗时及配置和清单哈希。
- `checkpoints/seed_0/`、`checkpoints/seed_1/`、`checkpoints/seed_2/` 各有一个 `best.pt`。
- `logs/dqn/formal_seed_0/` 至 `logs/dqn/formal_seed_2/` 分别保存训练曲线、每步损失、验证明细、运行配置哈希及 CPU 复核输出。

在 VS Code 的项目 PowerShell 终端使用本机 Python 运行。重跑时使用新的输出目录。

```powershell
foreach ($seed in 0,1,2) {
    & 'D:\python\python.exe' -X utf8 -B .\src\train_dqn.py --config .\config_frozen.json --seed $seed --device cuda --output (Join-Path '.\logs\dqn' ('formal_repro_seed_' + $seed))
    if ($LASTEXITCODE -ne 0) { throw ('Training failed for seed ' + $seed) }
}
```

以上得分来自验证集。最终测试使用 A07 共同确认的配置、混合权重、三份检查点和测试清单。
