# MMLU-Pro 预算路由实验 · B 端交接

两组实验共享 4,000 个题号，按 2,400 / 600 / 1,000 划分。六模型组每 50 题可用 7,500 Total Token，三模型组每 50 题可用 0.005853 元。用缓存作答进行策略回放，运行以下命令无需 API 密钥。建议解压到可写的短路径，在包根目录打开终端。

## 恢复在线输入

以下命令均从 online 目录运行。先下载安装依赖，并从官方页面下载测试集 Parquet。[官方测试集](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/main/data/test-00000-of-00001.parquet)

~~~powershell
python -m pip install -r requirements-acquisition.txt
python -B -X utf8 restore_inputs.py --source-parquet test-00000-of-00001.parquet
~~~

恢复脚本校验 Parquet 的 SHA-256，以题号重建题干和选项并与评分元数据拼合，再校验 16 个生成文件与实验原件的 SHA-256。一切核验和评分回放均使用本地文件。

## 先运行一个回合

使用 Python 3.12 的标准库，以下命令核对 SHA-256，并从两组种子 0 的首个测试回合重算原始作答和花费。

```powershell
python -B -X utf8 reproduce.py smoke
```

预期六模型答对 30/50，花费 6,853 Token。三模型答对 30/50，花费 0.005094 元，原始整数账本显示为 5094。

## 从冻结权重复算两组排名

已有相同依赖时直接运行第二条命令。参考环境为 Python 3.12.0、PyTorch 2.11.0、scikit-learn 1.6.1，完整版本见 requirements.txt。冻结推理使用 CPU，重训使用 CUDA 版 PyTorch，归档设备为 RTX 4070 Laptop，PyTorch 2.11.0+cu128。

```powershell
python -m pip install -r requirements.txt
python -B -X utf8 reproduce.py replay
```

脚本在解压目录旁创建临时副本，依次重算六模型基础对照、三模型和六模型优化版，约需 1 至 3 分钟。它比较验证和测试的完整动作、奖励、余额及排名，并按相同回合重算两组配对区间。末行应为 Full replay OK。六模型先显示 19 个初始策略的结果，最后纳入优化文本 DQN。旧版与优化版同时保留，便于核对改进。结果来自同一题序上的方案比较。

## 查找数据与结果

以下路径均相对 outputs/online_expanded_4000。

| 路径 | 内容 |
|---|---|
| results/six_token、results/three_cny | 两套评分表、题面与答案、费用与用量、固定回合和来源索引 |
| experiments/六模型或三模型目录/policies | 原始网络、配置、训练曲线、预测器、检查点与种子记录，目录名为 six_token 或 three_cny |
| experiments/three_cny/test/ranking.csv | 三模型 16 种策略，文本规则加 DQN 平均答对 467.33 题 |
| six_text_followup/排名与分析.md | 六模型完整 20 种策略，优化文本 DQN 平均答对 497 题 |
| six_text_followup/shaped | 选定的三个权重和训练日志。plan.json、frozen.json、results.json 及逐题轨迹在其上一级目录 |
| train.py、evaluate.py、tune_six_text.py | 原始训练、基准比较和补充实验入口 |

本目录下的两个模型项目沿用早期目录名称，提供环境、预测器、预算掩码、DQN、LinUCB、Oracle DP 及初始超参数。主程序按扩充后的清单加载数据。outputs/在线实验_完整排名 提供共用方法与配置。以 [总报告](../report.pdf)、six_text_followup/results.json 和三模型 test/summary.json 为最终结果入口。

## 可选 GPU 从头训练

在另一份新解压副本中，从包根目录执行以下命令。先将已完成的训练目录改名留存，使脚本从头训练。不同软件或硬件环境可能改变训练轨迹。复算原始排名使用上面的 replay 命令。

```powershell
Set-Location outputs/online_expanded_4000
Rename-Item -LiteralPath experiments -NewName archived_experiments
Rename-Item -LiteralPath six_text_followup -NewName archived_followup
python -X utf8 train.py six_token
python -X utf8 train.py three_cny
python -X utf8 evaluate.py six_token
python -X utf8 evaluate.py three_cny
python -X utf8 tune_six_text.py fit
python -X utf8 tune_six_text.py test
```

## 大模型路由基准与数据来源

evidence_llm_router 含课堂反馈后增加的 DeepSeek-V4.1-Flash 路由基准。两组各回放原实验的 500 题。frozen.json 保存模型、选模提示词与预算，summary.json 汇总调用和成绩，各组 ranking.csv 与 decisions.json 保存排名和动作明细。

六模型组中，大模型路由与固定 Qwen3.5-27B 各答对 213 题，按答对数并列第 5。归档 CSV 对同分再按答题成本排序，大模型路由列第 6。

题源为 [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)，作答来自硅基流动。回放使用 PyTorch、NumPy 与 scikit-learn。合稿保留复算用的评分表、配置、权重与决策。采集清单中的原始流水哈希用于对应 B 端本地归档。完整请求流水和旧独立题包见原 B 端本地实验包。七模型结果及复现入口见 [离线模块](../offline/README.md)。

### 表 5 独立核验

在本目录执行以下命令。第一条根据冻结的 500 题前缀和 611 条用量记录，逐步重算可支付动作、预算余额、得分、名次和费用。第二条在原 300 道验证题上测试原路由脚本的输入和环境接口，使用确定性选模模拟调用。两条都无需网络或密钥。

~~~powershell
python -B -X utf8 verify_table5.py
python -B -X utf8 outputs/llm_router_benchmark/run.py --mode dry --workers 2
~~~

原路由脚本的 SHA-256 与表 5 的冻结记录一致。dry 结果写入 outputs/llm_router_benchmark/results/dry。实际按原提示调用由同一脚本的 smoke 与 test 模式提供，需要用户自行配置 SILICONFLOW_API_KEY。使用新 API 运行产生的是新结果，历史表 5 用留存日志复算。[表 5 冻结参数](evidence_llm_router/frozen.json) · [精简用量账本来源](evidence_llm_router/usage_ledger_provenance.json)

### 扩充采集源码

outputs/online_expanded_4000 下的 plan.py、acquire.py 和 package.py 分别对应冻结扩充计划、分模型采集和结果整理。原请求构造、解析修复和采集器依赖也随包保留。在本目录运行以下命令可校验冻结清单、缓存分配和请求格式。第二条使用本地文件构造请求，不发出 HTTP 调用。

~~~powershell
python -m pip install -r requirements-acquisition.txt
python -B -X utf8 check_acquisition.py
~~~

核验预期为 2,000 道扩充题、2,456 条沿用作答记录、15,544 个计划采集的题目与模型组合。原采集记录共 15,956 次请求。原程序的采集续跑与打包依赖原工程布局，包括 collect_new.py 中 HANDOFF 指向的请求协议以及 B 端本地 SQLite 账本。从头重新抽样另需官方 Parquet、旧独立题的冻结清单、既有作答缓存及排除清单。沿用随包冻结输入即可核对这次实验的实际选题。[采集清单](outputs/online_expanded_4000/results/collection_manifest.json) · [在线数据来源与分发范围](DATA_SOURCES.md)

### GPU 重复计时

对六模型的三套奖励整形配置，各重新训练三个种子、每种子 600 回合，依次完成三轮。每轮三项总耗时为 91.42、88.71、85.17 秒，均值 88.43 秒，样本标准差 3.14 秒。每项计时前后做 CUDA 同步，包含该项训练器初始化、图捕获、训练、验证与权重写入。题目读入、文本预测拟合、轮次间准备及 API 采集时间在计时范围之外。报告表 8 的两组基础配置 180 秒与 386 秒分别来自各自单次运行日志。

~~~powershell
python -B -X utf8 measure_gpu.py --out timing-new --repeats 3
~~~

GPU 复测需要 CUDA 版 PyTorch。脚本在指定新目录记录各轮日志与分项时间，临时权重保存在该次计时目录内。[分项原始计时](evidence_gpu_timing/raw.csv) · [三轮统计与设备版本](evidence_gpu_timing/summary.json)
