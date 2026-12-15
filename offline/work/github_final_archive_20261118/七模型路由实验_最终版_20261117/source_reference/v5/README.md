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

## 统一评估和 A07

阶段 5、6 的三份权重与静态混合概率由 [待确认运行计划](handoff/final_run_plan.pending.json) 固定。以下命令在项目根目录的 VS Code PowerShell 中运行。使用现有 Python 和 PyTorch，评估在 CPU 上运行。

```powershell
python -X utf8 -B src/run_frozen_evaluation.py --split val --plan handoff/final_run_plan.pending.json --output results/validation/full_v1
```

每次使用新输出目录。完整矩阵为 20 次运行、400 个回合、40,000 条逐题记录。输出包括合并的 `episodes.csv`、各次运行的 CSV 和 JSONL、带运行计划哈希及 Git 提交的 `run.json` 和 `summary/comparison.html`。

双人核对三份权重、静态混合、配置和测试清单后，把双方实际同意的时间与来源记录到 `agreements.json` 的 `final_test_A07`，并将共同核对的计划保存为 `artifacts/final_run_plan.json`。[待确认示例](handoff/A07.pending.example.json) 中的两个确认值均为 false。A07 的文件哈希必须与计划及实际文件一致。

```powershell
python -X utf8 -B src/run_frozen_evaluation.py --split test --plan artifacts/final_run_plan.json --check-only
python -X utf8 -B src/run_frozen_evaluation.py --split test --plan artifacts/final_run_plan.json --output results/test/final_v1
```

先通过第一条命令，再执行第二条。正式测试交回合并成绩、20 组逐题轨迹和运行记录、双方确认的 A07、最终计划及实际代码提交。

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
