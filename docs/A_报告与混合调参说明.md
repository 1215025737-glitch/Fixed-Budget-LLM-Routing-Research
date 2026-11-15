# A 负责的混合调参工具和报告准备

本补充包继续沿用已冻结的七模型、成本 1.5、预算 300 和验证协议，不改变 A01—A06，也不提前确认 A07。原 v5 ZIP 不必重发为完整版，新增文件合并到各自目录即可。

## 你现在可以直接运行

将补充包内容解压到 v5 项目的根目录，与 src、tests、docs 同级对应合并。保留前一份基准补充包；本包也附带原基准源码和测试的相同副本，方便缺文件时补齐。没有修改冻结配置。

打开 Anaconda Prompt，进入能看到 config_frozen.json 的那一层：

```bat
cd /d "D:\多模型路由项目_v5"
python src\tune_mixture.py --check-only
python -m unittest discover -s tests -p "test_*.py" -v
```

check-only 应显示：71 个候选、种子 [0,1,2]、每种子 20 回合，共 4260 个验证回合评估。它只检查现有验证输入，不运行候选、不产生概率、不需要 GPU 或同学的新环境。

单元测试使用专门构造的临时评估结果，检查选择逻辑，不是实际 benchmark 成绩。不要把测试中出现的分数填进报告。

## 同学的公共评估器完成后

保持同一个工作目录，运行：

```bat
python src\tune_mixture.py --config config_frozen.json
```

程序对每个候选和每个策略随机种子，调用同学的 src/evaluate_multi.py 中的 evaluate_policy；每次处理相同的 20 个验证回合。它只加载 data/val.jsonl，不加载测试集评分。

选择顺序：验证平均累计奖励最高；同分选平均费用最低；仍相同选候选编号最小。71 个候选必须全部完成，不能只保留已经跑出的好结果。

输出位于 results/validation/mixture/：

- candidate_summary.csv 和 .json：全部候选排名及概率。
- validation_episodes_with_candidate.jsonl：带候选编号封装的原始逐回合结果，原 episode_result 字段不变。
- mixture_weights.json：最终验证选中的固定概率及配置、协议、清单和原始结果哈希。
- candidate_000/seed_0/ 等目录：公共评估器保存的原始文件。

运行失败会保留 FAILED.json 和已完成候选，但不会产生最终 mixture_weights.json。为保留记录，不覆盖已有输出；修复后使用新的 --output 路径重跑。混合概率确定后留待 A07 与检查点一起确认，再进行最终测试。

## 给 B 的返回值要求

evaluate_policy 的调用参数保持交接包第 06 部分不变，返回值明确为 list[dict]，每个字典是一行 interfaces/episode_result.schema.json 定义的回合结果。不是返回 CSV 路径或只返回汇总均值。

```python
rows = evaluate_policy(
    records_by_id, val_manifest, config, policy, policy_seed, output_dir,
    method_name='static_mixture', training_seed=None, checkpoint_path=None,
)
return rows
```

每次应返回 20 行，episode_id 对应验证清单，policy_seed 填外层传入的 0/1/2；内部每回合派生随机种子的规则仍由公共评估器统一执行。config_sha256 为配置文件哈希，protocol_sha256 为 protocol_manifest.json 哈希，manifest_sha256 为 val_episodes.json 哈希。

total_reward、费用和计数必须相互一致，费用按原仿真单位输出。整数计数字段返回 Python int，空训练种子和检查点字段用 None，条件得分在没有回答时为 None。工具会拒绝缺回合、错误划分、错误配置、超预算或费用与动作数不符的结果。

## 报告部分已准备

report/报告初稿_方法与实验.md 已写好问题定义、数据、冻结模型成本、基准策略、DQN 计划设置和评价协议。当前没有实验结论，正式结果产生后再填写结果分析。

你现在不用另外抄写或整理理论笔记。把上述两条命令的输出发来即可检查本地是否顺利接上；后面我会将实际运行结果与报告统一汇总。
