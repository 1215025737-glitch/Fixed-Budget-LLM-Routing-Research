# 在线实验的数据来源与分发范围

本目录随课程核对包交付。仓库的公开分发范围由组员确认。下列来源分别对应题库、候选模型、服务输出和本组实验记录。

| 对象 | 核对结果与包内处理 |
| --- | --- |
| MMLU-Pro 题面、选项和标准答案 | TIGER-Lab 官方数据卡标为 MIT。论文附录 A.5 另列原版 MMLU、TheoremQA、SciBench 与 STEM 网站的来源条件。课程分支保留复算用的题号和答案索引，题面和选项从官方 Parquet 在本地恢复。 |
| 九个千问候选模型 | 官方模型卡均标为 Apache-2.0。实际实验使用硅基流动服务，7B 的 Pro 前缀为平台请求标识。包内的训练权重是本组 DQN 路由器的检查点。 |
| 千问作答与 DeepSeek 选模 | 原请求由硅基流动 API 执行。平台协议第 4.2 节规定使用输出须遵守模型提供方的许可及第三方权利约束。评分表保留选项字母、正误、用量和状态，表 5 账本保留路由动作、用量与重算费用所需字段。原始响应文本、完整网络日志及账号密钥留在本地。 |

题库官方出处为 [数据卡](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/main/README.md)、[数据文件](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/main/data)和[论文附录 A.5](https://papers.nips.cc/paper/2024/file/ad236edc564f3e3156e1b2feafb99a24-Paper-Datasets_and_Benchmarks_Track.pdf#page=18)。

六模型组使用 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)、[Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B)、[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)、[Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)、[Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B)和 [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)。三模型组使用 [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)、[Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct)和 [Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct)。

DeepSeek 路由基准采用归档中的平台 ID。直播结果随服务版本和模型响应改变，核验表 5 应用留存的选模决策和账本。[DeepSeek-V4.1-Flash 平台页面](https://cloud-rd.siliconflow.cn/models/deepseek-ai%2FDeepSeek-V4.1-Flash) · [硅基流动平台使用协议](https://api-docs.siliconflow.cn/docs/legals/terms-of-service)

## 本地获取与复算

MMLU-Pro 官方 Parquet 与扩充计划的源文件 SHA-256 记录在 outputs/online_expanded_4000/input/freeze.json。恢复脚本以 question_id 对齐冻结题单，过滤空值和 N/A 选项，重编 A 至 J，并合并归档的作答字母、费用、用量等结构化元数据。脚本校验生成的 16 个文件与原实验逐字节一致。[恢复命令](README.md#恢复在线输入)

公开发布时可单独发布代码、配置、来源与聚合结果。按本地许可核对结论处理含题面、逐题 API 输出或可反推原始内容的输入和日志。模型卡许可、数据集许可和平台输出条款分别适用。
