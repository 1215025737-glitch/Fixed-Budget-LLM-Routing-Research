# 七模型离线实验的数据来源与分发说明

核对日期为 2026 年 12 月 14 日。本说明仅覆盖组员 A 整理的七模型离线模块。课程要求无法直接分发的数据提供获取方式与预处理步骤。本模块采用官网取数、本地恢复、对照原档哈希的方式。

## 核对结果

| 来源 | 可核实的信息 | 本包的处理 |
|---|---|---|
| [RouterBench 数据卡](https://huggingface.co/datasets/withmartian/routerbench/blob/main/README.md) 和 [文件目录](https://huggingface.co/datasets/withmartian/routerbench/tree/main) | 发布方列出多种基准及模型记录。核对时未找到明确覆盖整份零样本题面、模型记录、成本与逐题评分表的再分发条款。[代码仓库的 MIT 文本](https://github.com/withmartian/routerbench/blob/main/LICENSE)适用于相应软件，不能据此推定另行托管的全部数据取得同一许可。 | 不随包提供源快照或抽取出的题面和逐题真值表。 |
| [HellaSwag 数据卡](https://huggingface.co/datasets/Rowan/hellaswag) 和 [原项目](https://github.com/rowanz/hellaswag) | 未从核对到的数据卡确认本次使用的 RouterBench 改写题面及评分的分发范围。 | 不附题面、选项和正确答案。 |
| [原版 MMLU 数据卡](https://huggingface.co/datasets/cais/mmlu) 和 [原仓库许可](https://github.com/hendrycks/test/blob/master/LICENSE) | 标注 MIT。该标注不能代替 RouterBench 附加评分的授权。 | 不附 3,000 题原文、逐题评分和预览。与 B 的 MMLU-Pro 在线模块分开。 |
| [WinoGrande 官方说明](https://github.com/allenai/winogrande/blob/master/README.md) | 数据标注 CC-BY，代码标注 Apache 2.0。 | 不附 1,200 道题的原文和评分。 |
| [ARC 数据卡](https://huggingface.co/datasets/allenai/ai2_arc) | 标注 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。 | 不附 1,400 道 ARC-Challenge 题的原文和评分。 |

以上记录说明本次采取的分发范围，不代表取得发布方的额外授权。使用者应自行阅读发布方和原任务的适用条款。需要进一步公开原始内容、模型输出或其他衍生数据时，先向相应权利方确认范围。仓库可见性本身不能代替许可。

## 从原始文件恢复

1. 由使用者直接访问 [RouterBench 官方 0-shot 文件页](https://huggingface.co/datasets/withmartian/routerbench/blob/main/routerbench_0shot.pkl)，查看条款后使用页面的 Download 或[官方文件链接](https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl)下载。保存在仓库及提交目录之外。只需要这个文件，使用本地历史评分无需请求模型 API。原课题实验采用的版本为 99,567,659 字节。
2. 按 [README](README.md) 安装依赖并运行 `prepare_data.py`。脚本读取本地文件，先检查 SHA-256，再以受限反序列化器加载同一份字节。不要使用不可信的 pickle、模型或脚本。官方文件如已变动，应在[历史版本](https://huggingface.co/datasets/withmartian/routerbench/commits/main)查找匹配的快照，不要关闭校验。

   ```text
   ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d
   ```

3. `restore/index.json` 仅记录恢复所需的样本编号、顺序、模型名、相对路径和校验参数。按编号匹配零样本记录，依照原格式恢复 HellaSwag 的训练、验证和测试候选数据（6,025 / 2,008 / 2,009）。原始文件含 11 个模型的列，策略仅使用配置规定的 7 个。另恢复 WinoGrande、ARC-Challenge 和原版 MMLU 三个固定清单。MMLU 直接复原冻结后的 3,000 题，保留原筛选审计记录，不重新筛选，也不读取 B 的在线数据。审计文件中的预览哈希仅为溯源保留，程序不生成预览。
4. 根据已记录动作和官方评分恢复 10 份轨迹及 1 份早期训练诊断的奖励字段。文本预测器从 HellaSwag 训练集重建词表，用归档系数保留推理精度。校验 5 份数据内容、11 份日志、两处预测器文件。MMLU 核验压缩包内的评分文件，外层 ZIP 的时间戳和预览文件不参与对照。词表序列化与 Python、joblib、scikit-learn 和 NumPy 版本相关，推荐使用实测版本。失败时请保留报错，重新选择空闲路径，避免使用未完成的副本。
5. 仅在带有 `LOCAL_ONLY.txt` 的恢复目录运行完整回放。不要提交该目录、源文件、逐题明细、重建词表或临时输出。组内合并和课程提交都使用初次解压的 `offline/`。保留 `.gitattributes` 以避免换行改变哈希。课堂旧版的局部 `.gitignore` 会忽略必要日志，故随分发材料另存为 `restore/v5_gitignore.txt`，恢复时放回原位置。

## 保留的项目成果

本组的路由代码、训练和验证配置、44 个小型 DQN 检查点、文本预测器去词表后的参数、项目预测概率、无奖励的动作记录、汇总与回合级统计、计时及来源清单随包保留。七个候选大模型的本体权重无需下载，包内也没有这些权重。课堂快照中的 `manual_three_questions.json` 为代码测试用的合成 Q1～Q3。文件名带“独立确认题单”的历史 ZIP 仅保留策略配置清单，不含新题或其答案。

本说明不覆盖在线 API 返回内容、MMLU-Pro 题面、个人信息或第三方在线模型的发布许可。公开仓库前还应分别核对在线模块、人员信息及已有 Git 历史。不要把本说明当作整个仓库可以无条件公开的证明。
