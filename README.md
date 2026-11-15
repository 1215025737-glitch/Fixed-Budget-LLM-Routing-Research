# 七模型 DQN 预算路由

## 阶段 6 正式训练结果

DQN 已用种子 `0、1、2` 各训练 500 回合。三个最佳检查点的验证集每请求得分分别为 **0.5815、0.5615、0.5925**，平均 **0.5785**。最终测试待 A07 共同确认。

- [阶段 6 验收报告与复现命令](artifacts/stage6/stage6_report.md)
- [60 个验证时点的汇总表](artifacts/stage6/validation_summary.csv) · [检查点哈希与选模指标](artifacts/stage6/selected_checkpoints.json)
- [种子 0 权重](checkpoints/seed_0/best.pt) · [种子 1 权重](checkpoints/seed_1/best.pt) · [种子 2 权重](checkpoints/seed_2/best.pt)
- [正式训练日志](logs/dqn) · [阶段 5 DQN 联调验收](artifacts/阶段5_DQN联调验收.md)

## 环境与公共评估器

v5 的阶段 3 实现了七模型预算环境，阶段 4 实现了公共评估器。模型顺序、成本和预算以 `config_frozen.json` 为准，验证与测试清单在 `artifacts/protocol/`。策略接入方式和输出字段见 [阶段 4 验收](artifacts/阶段4_公共评估器验收.md)。

## 验证当前版本

在 VS Code 打开仓库，在 PowerShell 中使用已有的 Python 3.12 环境运行：

```powershell
python -B tools/check_package.py --strict
python -B tools/verify_protocol.py
python -B -m unittest discover -s tests -v
python -B src/evaluate_multi.py --config config_frozen.json --mode baselines --split val --output-dir results/validation/fixed_0
```

如果 `python` 指向系统别名，在 VS Code 选好解释器，或把命令开头换成 `& '解释器完整路径'`。复跑评估时使用新的输出目录。

## 两人协作

首次用 GitHub 私有仓库的 HTTPS 地址克隆。工作前更新 `main`，为这一项任务创建分支，然后通过 Pull Request 合并。

```powershell
git switch main
git pull --ff-only
git switch -c feat/baselines
# 修改后用 git add 添加本次修改的文件
git commit -m "Implement routing baselines"
git push -u origin feat/baselines
```

`git log --oneline --graph --all` 可查看历史。原始冻结文件的字节参与 SHA-256 校验。正式修改冻结口径时，同步更新约定记录与协议。临时评估输出写入 `results/`，已验收的示例留在 `artifacts/`。
