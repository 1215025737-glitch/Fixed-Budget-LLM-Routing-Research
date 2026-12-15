# B1 真实预测接入交接包

## 必须接收的文件

1. `train_oof_predictions.jsonl`：6025 条训练集 OOF 预测，供十维 DQN 训练环境按 `sample_id` 接入。
2. `prediction_manifest.json`：训练预测的模型顺序、哈希和数据来源说明。
3. `val_text_predictions.jsonl`：2008 条验证集预测，供验证环境联调和开发评估。
4. `val_text_manifest.json`：验证预测的模型顺序、哈希和拟合方式说明。
5. `extension_config.proposed.json`：冻结的七模型、成本、预算、状态维度和预测器配置。

## 已核对的固定口径

- 模型顺序：Mistral、WizardLM、Mixtral、Yi、Claude Instant、GPT-3.5、GPT-4。
- 成本：`[1, 1.5, 3, 4, 4, 5, 50]`。
- 预算：`300`；每回合题数：`100`。
- 状态：原三维状态加七个预测值，共 10 维。
- 动作：七个模型加 skip，共 8 个动作。
- 预测值只是文本特征预测器输出的模型得分估计，不是已校准的置信度。

## B 收到后要做什么

1. 将两个 JSONL 按 `sample_id` 读成字典，并校验 manifest 中的模型顺序和哈希。
2. 训练环境使用 `train_oof_predictions.jsonl`，验证环境使用 `val_text_predictions.jsonl`。
3. 先跑 B1 环境测试，再做小规模 smoke 训练。
4. 确认状态维度为 10 后，再训练十维 DQN；旧三维环境和旧权重不要覆盖。
5. 将训练日志、验证结果、使用的 manifest 哈希和新增代码交回 A。

## 不要做的事情

- 暂时不要读取或运行最终测试集。
- 暂时不要修改冻结的七模型、成本和预算配置。
- 不要把预测值写成“模型自信度”或“已校准概率”。
- 不要删除旧版三维 DQN 结果。
