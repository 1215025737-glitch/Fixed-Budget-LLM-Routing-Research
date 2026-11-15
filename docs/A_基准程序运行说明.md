# A 负责的基准策略补充

这部分是你可以先完成的可运行代码，不依赖同学的新版环境、PyTorch 或 GPU。

## 运行位置

在解压后的 v5 交接包、能看到 `00_先读我.html` 的那一层打开 CMD 或 Anaconda Prompt。

```bat
cd /d "D:\多模型路由项目_v5"
python tools\demo_baselines.py
python -m unittest discover -s tests -p "test_baselines_multi.py" -v
```

程序当前只检查策略给定状态时的动作、预算和动作掩码，不计算真实 benchmark 成绩；公共评估器由 B 负责接入。

## 11 个方法

`fixed_0` 到 `fixed_6`：各自固定一个模型，模型不可支付就跳过，不回退其他模型。

`uniform_affordable`：在当前可支付模型中均匀随机，不主动随机跳过。

`reserve_random`：优先选择支付后还能为剩余请求保留最低成本的模型；无预留可行模型时退回可支付集合。

`static_mixture`：使用固定概率；先限制预留可行集合，再归一化；可行集合概率和为 0 时均匀回退。正式概率必须由验证集 71 候选选择后传入。

`reserve_mean_greedy`：在预留可行集合中选择训练集平均得分最高的模型；并列按成本低、动作编号小处理。

代码所在位置：`src/baselines_multi.py`。策略只接收 `obs` 和三个公开字段：`remaining_budget`、`remaining_requests`、`action_mask`；不会读取 scores、当前 sample_id 或未来记录。

## WizardLM 1.5 的实现

策略内部把成本转为半单位 ticks 做精确比较：`[2,3,6,8,8,10,100]`，预算 600。外部接口仍使用冻结配置的 `[1,1.5,3,4,4,5,50]` 和预算 300，不要把 600 传给策略。

## 目前不要做的事情

- 不在这里实现 DQN；B 负责网络和训练。
- 不使用验证或测试 score 为当前题选择动作。
- 不把训练均值当作逐题答案；它只给 `reserve_mean_greedy` 使用。
- 不把 demo 输出当成最终实验成绩；等 B 的公共评估器后统一运行。

## 交给 B 的内容

把 `src/baselines_multi.py`、`tests/test_baselines_multi.py` 和本说明发给 B，告诉他公共评估器应调用：

```python
policy.reset(seed)
action = policy.act(obs, {
    'remaining_budget': info['remaining_budget'],
    'remaining_requests': info['remaining_requests'],
    'action_mask': info['action_mask'],
})
```

公共评估器不能直接把完整环境 `info` 传入策略，因为 `last_step` 和未来相关字段应留在日志层。
