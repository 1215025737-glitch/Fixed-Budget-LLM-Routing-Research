# A侧成果同步说明（2026-11-15）

本次追加A侧已完成的基准、训练集分析、混合验证与结果核查工具。以原main中七模型冻结配置、环境和公共评估器为基础，不改变模型/成本/数据划分/实验协议，不修改A01—A07确认记录。

## 关键结果

- 71候选、3策略种子、每种子20回合，共4260个验证回合，全部完成。
- 验证选择候选13：Mistral 7B权重0.25，Yi-34B权重0.75，其余0。
- 每100题平均得分59.65，平均仿真费用297.95，覆盖率100%。
- 权重受到预留可行集合限制，实际平均调用约34次Mistral、66次Yi；不是固定25/75次。
- 这是验证集选择结果，尚未完成最终测试，A07仍待真实共同确认。

## 代码与明细

- src/baselines_multi.py：11个基准。
- src/tune_mixture.py：71候选验证；已修复重复创建输出目录，交由公共评估器创建每个种子运行目录。
- src/analyze_training.py：只读训练集分析。
- src/summarize_results.py：最终/初步结果核查与汇总。
- tests/新增4份A侧测试。与main已有14项测试合并后，在阶段3/4交接验收时共76项通过。
- artifacts/baseline_validation_v1/：真实选中权重、完整候选排名、4260行回合明细。
- artifacts/training_analysis_v1/：真实训练集分析JSON和HTML。
- artifacts/A_delivery_v1/stage34_import.json：此前合并验收记录。
- report/报告初稿_方法与实验.md：方法与实验设计草稿，最终成绩待真实测试后补齐。

## 合并后在仓库根目录检查

以下命令可用CMD或Anaconda Prompt，不要求PowerShell：

~~~bat
python -B -m unittest discover -s tests -p "test_*.py" -v
python src\tune_mixture.py --check-only
python src\summarize_results.py --check-only
~~~

如需独立重新验证71候选，用新的输出目录：

~~~bat
python src\tune_mixture.py --output results\validation\mixture_reproduction_01
~~~

正式测试使用归档的 artifacts/baseline_validation_v1/mixture_weights.json；它的SHA256及三个实际checkpoint就绪后，再共同确认A07。不要根据测试成绩改混合概率。

## 文件位置与本机说明

仓库.gitignore忽略results/。本次将已确认的真实结果复制归档到artifacts/，文件内容与本机results/对应文件完全相同。原本机结果不移动、不删除。

部分既有A侧文档中保留作者电脑的目录示例；同学应在自己克隆后的仓库根目录执行命令，无需创建相同的C盘或D盘路径。

本上传文件夹只含本次要添加的文件，上传时在新分支中合并目录；不要删除main中已有文件。
