# A：结果核查与汇总工具

本补充包用于已冻结的七模型 v5。基准演示成功后，可以先检查本工具是否就绪；不依赖同学完成环境，不需要 GPU，也不需要现在手动整理成绩。

## 现在只做这一项

打开 **Anaconda Prompt**，逐行输入：

```bat
cd /d "C:\Users\surui621\Documents\Codex\2026-11-02\ba\outputs\multimodel_frozen_v5"
python src\summarize_results.py --check-only
```

应显示 `Frozen result-audit inputs OK.` 和 `expected episode rows: 400`。
这是配置与题目编号清单检查，不读取真实得分标签、不选择混合概率、不训练 DQN、不生成实验成绩，也不修改 A07。

本机文件已放在上述项目中，不需要再次解压。独立 ZIP 供同学合并或备份：解压到 v5 项目根目录，让 `src`、`tests`、`docs` 分别合并。不会替代之前的基准包或混合调参包，也不包含它们的代码。

## 等同学返回什么

由同一公共评估器生成一个合并 CSV，严格遵循 `interfaces/episode_result.schema.json`。可约定保存为 `results/final/final_episodes.csv`；这是建议路径，不代表文件目前存在。

不要把候选混合策略的调参记录直接当作最终结果 CSV。每个最终方法每个种子每个回合一行，不额外添加列。

| 方法类别 | 方法数 | 每个方法运行数 | 每次回合数 | 结果行数 |
|---|---:|---:|---:|---:|
| fixed_0～fixed_6、reserve_mean_greedy | 8 | 1 | 20 | 160 |
| uniform_affordable、reserve_random、static_mixture | 3 | 3 个策略种子 | 20 | 180 |
| dqn | 1 | 3 个训练种子 | 20 | 60 |
| 合计 | 12 | 20 次运行 | 每次 20 | 400 |

CSV 中空单元格表示 null。随机基准的 `policy_seed` 为 0、1、2，`training_seed` 和 `checkpoint_sha256` 为空。DQN 的 `training_seed` 为 0、1、2，带实际 checkpoint SHA256；DQN 贪心评估和确定性基准的 `policy_seed` 可为空或固定填写 0，不作为三次随机重复。

还需同学保留训练/验证日志、真实模型权重、验证选出的 `mixture_weights.json`、逐题轨迹和最终运行计划。最终测试前，按原有约定共同确认 A07，填入真实配置/协议、三个 checkpoint 和混合概率文件的哈希。本工具只读取已有确认，不会替你们同意或填写。

## 拿到部分结果：只做初步检查

确认 CSV 实际放在上面建议路径后，在项目根目录运行：

```bat
python src\summarize_results.py --input results\final\final_episodes.csv --partial --output results\analysis\preliminary_01
```

`--partial` 允许缺少方法/种子/回合以及 A07 未完成；仍拒绝错误费用、重复行或不一致字段。报告醒目标为“初步核查”，缺失结果不补零，不能据此宣布 DQN 优于基准。若 CSV 在其他位置，替换 `--input` 后面的实际路径。

## 全部结果完成：生成正式汇总

确认 A07 已按实际情况完成、全部 400 行齐全后运行：

```bat
python src\summarize_results.py --input results\final\final_episodes.csv --output results\analysis\final_01
```

输出目录已存在时不会覆盖；再次分析用 `final_02` 等新名称。

每次生成：

- `comparison.html`：双击即可用浏览器打开的对比表。
- `summary.json`：每次运行及每个方法的汇总、各模型平均调用次数。
- `audit.json`：输入文件哈希、缺失行、版本核查及限制说明。

验证集结果可加 `--split val`，但必须使用验证回合清单对应的结果；验证结果用于选择，不得作为最终测试结论。程序不根据测试结果选方法或修改超参数。

## 具体核查和汇总方式

- 核对七模型成本 `[1, 1.5, 3, 4, 4, 5, 50]`、每回合预算 300、100 题、清单版本与回合编号。
- 根据各模型调用次数复算费用；允许精确的 0.5 单位，拒绝把内部双倍整数费用直接写进公共日志。
- 核对回答数、跳过数、二值得分累计与派生指标；无回答时条件得分必须为空。
- fixed 策略不能偷偷回退到其他模型；保留预算的策略在本配置下应覆盖全部题目。
- 主指标是“总得分 / 所有到达题目数”，跳过也计入分母。
- DQN 先求每个训练种子的 20 回合平均，再给出三个运行均值的均值和样本标准差；随机基准按策略种子处理。确定性基准只计一次，不伪造三次重复。
- 已回答题目的得分率使用“总得分 / 总回答数”，不简单平均各回合的条件得分率。

限制：汇总日志和清单哈希相符，不能单独证明实际逐题顺序、得分标签正确性、无状态泄漏或实际使用了选定混合概率；这些需要原始轨迹与实现共同检查。此工具比较记录中的权重哈希与 A07，不重新加载模型文件。三种子标准差是描述性统计，不是显著性检验。费用为仿真假设，不是实际 API 价格。A07 只检查已有记录，不证明确认发生在测试之前。

## 自查命令

```bat
python -B -m unittest discover -s tests -p "test_summarize_results.py" -v
```

测试使用临时生成的虚构记录，只用于验证程序，不属于项目实验结果；不会把虚构成绩写入正式结果目录。
