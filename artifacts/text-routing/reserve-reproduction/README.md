# 预算预留十维 DQN 复跑包

B 在 Python 3.12.0、PyTorch 2.11.0+cu128、CPU 单线程上跑了种子 0、1、2，各 500 回合。每 25 回合在同一组 20 个验证回合上评分，再按得分、花费和回合号选权重。包里提供了原代码、原权重、训练与验证输入、清单及完整日志。实验范围为 PILOT 开发验证。

| 种子 | B 的最佳回合 | B 的验证分 |
| ---: | ---: | ---: |
| 0 | 200 | 0.6235 |
| 1 | 450 | 0.6630 |
| 2 | 475 | 0.6095 |

三种子平均分为 **0.6320**，覆盖率均为 **100%**。

解压后在当前目录打开终端，使用已经安装 PyTorch 的 Python。Windows PowerShell 和 CMD 均可执行以下命令。

```powershell
python -X utf8 -B verify_reserve_reproduction.py --output A_checkpoint_check.json
python -X utf8 -B verify_reserve_reproduction.py --train A_rerun --output A_reproduction.json
```

第一条加载 B 已有权重，在 A 的 CPU 上逐回合核对历史得分、预算和覆盖率。第二条从头训练三个种子，输出每个种子的成绩、权重及日志哈希是否一致，以及第一条不同的 loss 记录。已有 A_rerun 时应换一个新目录名，也可以用 --rerun A_rerun 对已有结果重新生成核对报告。

请把 A_reproduction.json 交回，若有差异，再一起看 A_rerun 下对应种子的训练记录。跨电脑比较时保留报告中记录的两端环境版本和逐回合结果。

[打开 ZIP 下载页](reserve-dqn-repro-v1.zip)
ZIP 的 SHA-256 为 98223e2876e7b9c84be07014f38493a38038c02f21e567cc8534c94f0682db85。
