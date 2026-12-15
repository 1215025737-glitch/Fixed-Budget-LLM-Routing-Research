# 固定预算下的大模型路由研究

苏睿负责七模型离线模块、跨任务检验及 CPU 训练计时。吴方硕负责 MMLU-Pro API 采集、六模型与三模型预算实验、GPU 训练及大模型路由基准。两位组员共同核对结果与报告。

| 路径 | 内容 |
| --- | --- |
| [report.pdf](report.pdf) · [report.tex](report.tex) | 8 页合稿，含离线三轮计时、在线预算实验和 DeepSeek-V4.1-Flash 基准 |
| [slides.pdf](slides.pdf) | 23 页课堂展示稿，保留课堂汇报时的结果 |
| [offline/](offline/README.md) | 七模型离线代码、结果表和原始数据恢复说明 |
| [online/](online/README.md) | 六模型 Token 预算、三模型人民币预算和大模型路由基准 |

## 复现入口

在项目根目录运行以下命令。需要 Python 3.11 或更高版本。

`offline/.gitattributes` 和 `online/.gitattributes` 保留归档文件的原始字节。通过 Git 获取项目时，请保留这两个文件，以便在 Windows 上复核 SHA-256。

~~~bash
python -B -X utf8 offline/work/verify_handoff_files.py
python -B -X utf8 offline/quick_demo.py
python -B -X utf8 offline/verify_training_timing.py
~~~

离线首回合示例预期核验 100 次动作，成本 298.5/300，剩余 1.5。完整离线回放先依照数据说明从 RouterBench 官方快照恢复输入。[离线数据说明](offline/DATA_SOURCES.md)

在线实验推荐 Python 3.12。先下载匹配的官方测试集 Parquet 并恢复原始评分输入。表 5 与完整回放均可从恢复后的输入运行，使用已归档的模型选择和作答记录。[下载官方测试集](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/main/data/test-00000-of-00001.parquet)

~~~bash
python -m pip install -r online/requirements-acquisition.txt
python -B -X utf8 online/restore_inputs.py --source-parquet test-00000-of-00001.parquet
python -B -X utf8 online/reproduce.py smoke
python -B -X utf8 online/verify_table5.py
python -B -X utf8 online/check_acquisition.py
python -B -X utf8 online/reproduce.py replay
~~~

离线归档权重回放与在线评分回放使用 CPU。GPU 重训环境和命令见各模块 README。LaTeX 源文件使用 XeLaTeX 编译。

## 数据与模型

离线题面与逐题真值通过 RouterBench 官方文件本地恢复。在线模块使用 MMLU-Pro 官方测试集恢复题面，随分支保留复算所需的题号、评分、用量和决策。完整请求流水及旧独立题包存于本地归档。[在线数据来源与分发范围](online/DATA_SOURCES.md)

## AI 使用说明

使用 OpenAI Codex 辅助编写和核查代码、整理证据和编辑报告。通过冻结配置、文件校验、回合账本与策略回放检查实验结果。选模基准调用 DeepSeek-V4.1-Flash，其选模输出作为实验数据保存。

## 仓库与提交

项目仓库 [Fixed-Budget-LLM-Routing-Research](https://github.com/1215025737-glitch/Fixed-Budget-LLM-Routing-Research)。

**课程最终提交 ID** `c54632af0dfa6cadd5b5f9379e01cda985b6afd3`。提交 ZIP 从该提交导出。[固定提交标签 course-final-2026](https://github.com/1215025737-glitch/Fixed-Budget-LLM-Routing-Research/tree/course-final-2026) · [提交快照](https://github.com/1215025737-glitch/Fixed-Budget-LLM-Routing-Research/commit/c54632af0dfa6cadd5b5f9379e01cda985b6afd3)

课程提交目录与 ZIP 按要求使用两位组员学号命名。
