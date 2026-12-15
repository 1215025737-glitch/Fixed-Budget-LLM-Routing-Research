# 固定预算下的多模型路由 · 七模型离线实验（成员 A）

本目录对应报告第 2～4 节、第 8～9 节的七模型部分。实验在固定预算下逐题选择模型，比较固定调用、预留规则、DQN 和混合策略。模型作答来自历史评分表。回放不需要调用 API，不需要下载七个大模型，也不需要 GPU 或密钥。第 5～7 节的 MMLU-Pro 在线采集与回放由另一模块提供。

> **小规模可运行示例｜解压后可直接运行，无需原始题库**
>
> 在 `offline` 目录打开终端，使用 Python 3.11 及以上版本。以下三条命令只使用标准库，无需联网、安装第三方库、GPU 或密钥。
>
> ```bash
> python -B -X utf8 work/verify_handoff_files.py
> python -B -X utf8 quick_demo.py
> python -B -X utf8 verify_training_timing.py
> ```
>
> 第二条应输出 `PASS test_00 | 100 actions | cost=298.5/300 | remaining=1.5`。示例使用首个真实测试回合已冻结的长度预测概率和成本，逐步选择模型，核验 100 次动作及余额，生成 `generated/demo_actions.csv`。它不读取单题评分，也不据此计算准确率。第三条从三轮原始计时表复核表 8。

## 0. 恢复完整实验输入

分发包省略题面、逐题真值和含词表的预测器。先看[数据来源、许可核对和预处理说明](DATA_SOURCES.md)。若只需查看主要数字，可直接打开下方 `reference/` 表格。完整评分和后文回放需先执行以下操作。

1. 将 [RouterBench 官方文件](https://huggingface.co/datasets/withmartian/routerbench/blob/main/routerbench_0shot.pkl)下载到仓库外，文件名为 `routerbench_0shot.pkl`。
2. 从原始解压的 `offline` 目录执行以下 PowerShell 命令。推荐 Python 3.13.5。示例假定原始文件在 `D:/data/`。请按实际位置修改，并为输出指定仓库和提交目录之外的**新路径**。完整恢复要求使用固定依赖版本，CPU 版 PyTorch 用于后续推理和训练。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -B -X utf8 prepare_data.py --source D:/data/routerbench_0shot.pkl --output D:/rb_local
```

3. 看到 `PASS | private copy ready` 后，保持虚拟环境已激活，切换至新目录。下文第 1～4 节均在这个本地副本中执行。请勿把该目录合入仓库或课程 ZIP。

```powershell
Set-Location D:/rb_local
python -B -X utf8 demo.py
```

此时使用题目评分核对首回合，期望输出为 `PASS test_00 | 71/100 | cost=298.5/300 | remaining=1.5`，逐题结果在 `generated/demo.csv`。71% 仅属于第一个回合，长度预留规则的 20 回合平均为 65.40%。

Windows 建议使用短路径，保留文件字节和目录名。Linux 和 macOS 使用 `source .venv/bin/activate` 激活环境并替换磁盘路径。不要使用 Python 的 `-O` 模式，部分一致性检查依赖断言。只加载来源可信且通过校验的模型和数据。

## 1. 快速核验报告数字

以下命令也只依赖标准库。第一条检查随包文件，第二条核对课堂归档，从逐题和逐回合记录重新计算统计结果。

```bash
python -B -X utf8 work/verify_handoff_files.py
python -B -X utf8 work/reproduce.py smoke
```

通过时最后一行应为 `PASS tables 2-4 | 620 episode rows, 17 policies, 10 paired comparisons`。这一步使用已有记录。重新执行策略推理见第 2 节。

| 报告位置 | 可核对文件 | 核对内容 |
|---|---|---|
| 表 2 | [table2.csv](reference/table2.csv) | 七模型成本、作答上限、固定模型总答对率 |
| 表 3 | [table3.csv](reference/table3.csv) | 全部 17 种策略、课堂版和更新版、种子标准差、覆盖率、回合费用 |
| 表 4 | [table4.csv](reference/table4.csv) | 按正文顺序给出 10 项配对差、区间、题数与回合数 |
| 第 3.2 节 | [验证选参](reference/length_validation.csv) · [历史测试](reference/length_test.csv) · [回合明细](reference/length_episodes.csv) | 统一长度输入的五档验证与两档历史回放 |
| 第 4、9 节 | [paired_contrasts.csv](reference/paired_contrasts.csv) | 22 项比较，含文本增益及版本间增益变化 |
| 七模型原训练存档 | [summary.json](outputs/预算300_gamma099_严格从头重训17策略比较/summary.json) | 训练总墙钟、六次任务耗时、入选配置与排名 |

`reference/` 为本次核对输出。新生成的结果写入 `generated/`，大规模回放临时文件写入 `.repro_scratch/`。表 2、3 的百分比已经乘以 100，表 4 的差值与区间用百分点表示。原始记录中的 `score` 和 `coverage` 是 0 到 1 的比例。

## 2. 从冻结权重重新回放

### 环境

沿用第 0 节安装的环境。实测 Windows、Python 3.13.5、PyTorch 2.15.0+cpu、NumPy 2.1.3、SciPy 1.15.3、scikit-learn 1.6.1、joblib 1.4.2、pandas 2.2.3。课堂快照保留原环境记录。环境差异可能影响重新训练的轨迹。

### 运行与验收

```bash
python -B -X utf8 work/reproduce.py classroom
python -B -X utf8 work/reproduce.py updated
python -B -X utf8 work/reproduce.py cross-task
python -B -X utf8 work/reproduce.py mmlu
python -B -X utf8 review_length.py
```

| 命令或模式 | 验收条件 |
|---|---|
| `classroom` | 验证原课堂归档并核对 17 种策略的 62,000 次决策。预测概率最大绝对差小于 1e−12，动作和得分严格一致 |
| `updated` | 回放更新版 17 种策略，620 条回合评分按策略、种子、回合配对核对 |
| `cross-task` | WinoGrande 1,200 题、ARC-Challenge 1,400 题，核对 208 条回合评分 |
| `mmlu` | 原版 MMLU 3,000 题，核对纯策略 240 条、混合与规则 480 条、折扣对照 180 条记录 |
| `review_length.py` | 加载三份更新版十维网络，统一验证与测试的 Q 输入为长度预测，验证选得 α=0.20，并核对历史测试两档的答对数与区间 |

跨任务实验直接沿用 HellaSwag 上训练并冻结的预测器和策略，目标任务不重新拟合。各模式可分别执行。回放使用本地恢复的数据，不读取在线实验数据。回放期间产生的临时摘要不用于还原训练计时。

## 3. 实验配置与结论边界

HellaSwag 训练集 6,025 题，验证与测试候选分别为 2,008 和 2,009 题，各固定抽取 2,000 题。每回合 100 题，共 300 个仿真成本单位。总答对率分母为所有到达题目，跳过计零。纯十维 DQN 使用预算、题数、题长以及七个文本正确率预测值，长度混合中 Q 网络的输入另见下表。

| 参数或策略 | 课堂归档 | 更新版主对照 |
|---|---:|---:|
| 折扣因子 γ | 1 | 0.99 |
| 两类规则成本系数 λ | 0.10 | 0.15 |
| 长度混合 α | 0.06 | 0.10 |
| 文本混合 α | 0.20 | 0.20 |
| 长度混合的 Q 输入 | 文本预测 | 原选参用文本预测，归档评分用长度预测 |
| 测试清单 | 20 × 100 | 与课堂版同题同序 |

- **版本差异**。纯十维 DQN 从 61.55% 升至 63.60%，与同期长度规则的差距缩小 1.45 个百分点。单独调整 γ 的验证对照为 +0.30，95% 配对区间 [−0.40, 1.02]，无法把版本差异全部归因于 γ。
- **长度混合**。主表沿用 65.60%，比同版纯长度规则高 0.20 个百分点，区间 [0.00, 0.40]。统一输入后，验证集在 0.01、0.03、0.06、0.10、0.20 中选出 0.20，验证 67.30%，历史测试 65.70%，相对纯长度规则高 0.30 个百分点，区间 [0.07, 0.53]。这次事后核查使用同一批历史题，主表与跨任务回放仍使用原归档配置。
- **文本混合**。相对同版纯文本规则，HellaSwag 为 +0.83 [0.30, 1.42]，原版 MMLU 为 +1.03 [0.64, 1.42]。两项区间均排除零，支持在这两批题上加入 DQN 的增益。换用其他基线，排名会变化。
- **MMLU 对照组**。更新版纯十维 DQN 为 54.97%。同环境重训的 γ=1 组为 51.26%，差值 +3.71。课堂归档的 γ=1 组为 54.68%，差值 +0.29，区间 [−0.38, 0.99]。
- **统计单位**。每个回合先平均训练种子，再计算策略差。以共同回合为单位有放回抽样 20,000 次，随机种子 1337，取 95% 百分位区间。HellaSwag 的 31 个策略与种子组合共用 20 个回合，620 条记录不能视为 620 个独立样本。区间仅反映固定权重下现有题单的回合波动，未涵盖重新训练、调参及多重比较带来的全部不确定性。

## 4. 训练与运行时间

完整回放无需重训。要从头训练更新版，使用下列命令。脚本读取目录内的课堂快照，启动三维和十维各三个种子，输出到 `outputs/fresh_099/`。选择尚未存在的输出名，保留原始记录。

```bash
python -B -X utf8 work/retrain_and_rank_300_gamma_099.py --gamma 0.99 --output-name fresh_099
```

种子 0、1、2，各训练 500 回合，每 25 回合验证。Adam 学习率 0.001、批量 64、经验池 20,000、预热 1,000 步、目标网络每 500 次梯度更新同步。以每次运行的 `config.json` 和 `run.json` 为准。课堂版从头训练命令见[课堂快照说明](work/github_final_archive_20261118/七模型路由实验_最终版_20261117/README_最终版.md)。本次对更新版三维和十维 DQN 的六个组合做了三轮完整训练计时。其他策略和跨任务结果使用归档权重。

### 表 8 的训练计时复核

六任务并行总耗时为 355.8 ± 31.9 秒（3 轮均值 ± 样本标准差）。三维和十维 DQN 的单任务核心训练耗时分别为 315.9 ± 28.7 和 328.6 ± 28.6 秒。 每个进程先做 25 回合预热，随后从头训练。各轮重复相同种子，只用于估计耗时波动。旧版表 8 的约 480 秒为含验证的单次归档记录。完整说明见[计时设计、逐轮结果与原始数据](reference/training_timing/README.md)。

```bash
python -B -X utf8 verify_training_timing.py
python -B -X utf8 benchmark_train.py --repeats 3 --output generated/training_timing
```

第一条从原始计时表快速复核，第二条执行 18 次正式训练，需使用新输出目录。

### 单独测量冻结策略回放

运行下列命令。

```bash
python -B -X utf8 benchmark.py
```

补充计时固定种子 0、α=0.10，单线程 CPU，重复回放同一批 2,000 题。预热两遍，再计时五遍。包含观测构造、合法动作选择、Q 推理、环境结算和回合汇总。读盘、加载权重、核对结果与写文件均在计时区间外。每遍应答对 1,316 题。原始耗时见[五次计时](reference/timing_runs.csv)，均值和样本标准差见[计时汇总](reference/timing_summary.csv)。本机实测为每 2,000 题 517.22 ± 16.43 毫秒（均值 ± 样本标准差）。此处衡量冻结策略回放，不能用于估计训练加速比。

## 5. 目录、数据与代码来源

- `work/github_final_archive_20261118/` 在完成本地恢复后保存课堂版源代码、训练、验证与测试数据、模型权重、源文件清单、原始训练日志及 A/B 双端核对记录。为移除本地账户路径，仅替换 `input_bundle/source_commit.json` 的本机来源路径并同步其文件清单，保留上游提交哈希。
- `work/` 顶层包含汇报后重训、验证、策略回放、配对统计和校验脚本。`outputs/` 保存预算 300 的主结果、γ 对照及跨任务材料。历史网格保留选型汇总与报告所需检查点，不要求重新运行全部探索网格。
- `data/routerbench_cross_task_frozen.jsonl` 和 `outputs/RouterBench_*.zip` 在本地恢复后保存跨任务输入、评分与协议。`HellaSwag_3000_独立确认题单.zip` 仅保留加载权重所需的 `experiment_manifest.json`。报告中的 3,000 题跨任务结果来自原版 MMLU，未把缺少七模型评分的 HellaSwag 新题计入分析。
- 数据来源为 [RouterBench 零样本历史评分](https://huggingface.co/datasets/withmartian/routerbench)，参见 [RouterBench 论文](https://arxiv.org/abs/2403.12031)、[HellaSwag](https://aclanthology.org/P19-1472/)、[MMLU](https://arxiv.org/abs/2009.03300)、[DQN](https://doi.org/10.1038/nature14236)。复用历史评分、PyTorch、NumPy、pandas 和 scikit-learn。原始数据的获取和分发范围见 [DATA_SOURCES.md](DATA_SOURCES.md)。归档中记录的旧分支和提交只用于追溯课堂版本。
- **成员 A 的工作**包括长度与文本预测输入的处理和核验、文本混合与权重选择、A 端独立复跑、汇报后的预算与折扣因子对照、跨任务冻结回放、配对统计和复现材料整理。七模型环境、课堂归档及双端验证为小组协作成果。在线 API 采集及对应方法的分工见全组说明。
- **AI 使用说明（成员 A）**。使用 OpenAI Codex 协助整理资料、编写和检查实验与统计脚本、核对报告数字、编写复现说明。通过原始决策与逐回合评分、训练配置、检查点哈希、重新执行策略以及与历史结果逐项比较进行验证。本说明仅覆盖成员 A 的工作。
