"""Prepare question-group splits and TRAIN-ONLY model statistics.

Usage:
  python prepare_hellaswag.py --input "D:/Downloads/routerbench_0shot.pkl"
Requires Python 3.10+, pandas and numpy. No torch, API key or GPU needed.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
from html import escape
import argparse
import ast
import hashlib
import importlib
import json
import pickle
import random
import re
import sys

import numpy as np
import pandas as pd

ALLOWED = {
    ('pandas.core.frame', 'DataFrame'),
    ('pandas.core.internals.managers', 'BlockManager'),
    ('pandas._libs.internals', '_unpickle_block'),
    ('numpy.core.multiarray', '_reconstruct'),
    ('numpy.core.numeric', '_frombuffer'),
    ('numpy._core.multiarray', '_reconstruct'),
    ('numpy._core.numeric', '_frombuffer'),
    ('numpy', 'ndarray'), ('numpy', 'dtype'), ('builtins', 'slice'),
    ('pandas.core.indexes.base', '_new_Index'),
    ('pandas.core.indexes.base', 'Index'),
    ('pandas.core.indexes.range', 'RangeIndex'),
}

class FrameLoader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f'Unsupported global: {module}.{name}')
        if module.startswith('numpy.core.') and np.__version__.split('.')[0] >= '2':
            module = module.replace('numpy.core.', 'numpy._core.', 1)
        return getattr(importlib.import_module(module), name)

def prompt_text(value):
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list) or not all(isinstance(v, str) for v in parsed):
        raise ValueError('Expected a string representation of a list of strings')
    return '\n\n'.join(parsed).strip()

def group_key(text):
    # Group exact prompts after whitespace normalization; not semantic deduplication.
    return hashlib.sha256(re.sub(r'\s+', ' ', text).strip().encode('utf-8')).hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def html_table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>'+escape(str(h))+'</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows) + '</tbody></table></div>'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with args.input.open('rb') as f:
        raw = FrameLoader(f).load()
    if not isinstance(raw, pd.DataFrame):
        raise ValueError('Expected pandas DataFrame')
    models = [c for c in raw.columns if c not in ['sample_id', 'prompt', 'eval_name', 'oracle_model_to_route_to'] and '|' not in c]
    d = raw.loc[raw.eval_name.eq('hellaswag')].copy().sort_values('sample_id').reset_index(drop=True)
    if not len(d) or d.sample_id.isna().any() or d.sample_id.duplicated().any():
        raise ValueError('Task must contain rows with unique nonempty IDs')
    d['question'] = d.prompt.map(prompt_text)
    d['group_key'] = d.question.map(group_key)
    groups = sorted(d.group_key.unique())
    shuffled = groups.copy()
    random.Random(args.seed).shuffle(shuffled)
    ntrain, nval = int(len(shuffled)*.6), int(len(shuffled)*.2)
    assignments = {g: ('train' if i<ntrain else 'val' if i<ntrain+nval else 'test') for i,g in enumerate(shuffled)}
    d['split'] = d.group_key.map(assignments)
    if d.groupby('group_key').split.nunique().max() != 1:
        raise ValueError('Question groups cross splits')
    # Full-data checks concern format only. No validation/test performance is summarized.
    for m in models:
        d[m] = pd.to_numeric(d[m], errors='raise')
        c = pd.to_numeric(d[m+'|total_cost'], errors='raise')
        if not d[m].isin([0,1]).all():
            raise ValueError(f'HellaSwag score not binary: {m}')
        if not np.isfinite(c.to_numpy()).all() or (c < 0).any():
            raise ValueError(f'Invalid cost: {m}')
    for split in ['train','val','test']:
        subset = d.loc[d.split.eq(split)]
        with (out/(split+'.jsonl')).open('w', encoding='utf-8', newline='\n') as f:
            for _, r in subset.iterrows():
                item = {'sample_id':r.sample_id, 'task':'hellaswag', 'question':r.question,
                        'scores':{m:float(r[m]) for m in models},
                        'recorded_costs':{m:float(r[m+'|total_cost']) for m in models}}
                f.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
    write_json(out/'split_manifest.json', [{'sample_id':r.sample_id,'group_key':r.group_key,'split':r.split} for _,r in d.iterrows()])
    tr = d.loc[d.split.eq('train')]
    stats = [{'model':m,'n':len(tr),'mean_score':float(tr[m].mean()),'mean_recorded_cost':float(tr[m+'|total_cost'].mean())} for m in models]
    stats.sort(key=lambda x:x['mean_recorded_cost'])
    cheap_cost = stats[0]['mean_recorded_cost']
    for r in stats:
        r['cost_ratio_to_lowest_mean_cost'] = r['mean_recorded_cost']/cheap_cost
    pairs=[]
    for low,high in combinations(stats,2):
        a,b=low['model'],high['model']
        aa,bb=tr[a].eq(1),tr[b].eq(1)
        pairs.append({'a':a,'b':b,'both_correct':int((aa&bb).sum()),'only_a_correct':int((aa&~bb).sum()),'only_b_correct':int((~aa&bb).sum()),'both_wrong':int((~aa&~bb).sum()),'mean_score_gain_b_minus_a':high['mean_score']-low['mean_score'],'mean_cost_ratio_b_to_a':high['mean_recorded_cost']/low['mean_recorded_cost']})
    write_json(out/'train_statistics.json', {'scope':'training split only','models':stats,'pairs':pairs})
    metadata = {'source_name':args.input.name,'source_sha256':hashlib.file_digest(args.input.open('rb'),'sha256').hexdigest() if sys.version_info>=(3,11) else hashlib.sha256(args.input.read_bytes()).hexdigest(), 'task':'hellaswag','seed':args.seed,'split_method':'Sort normalized-prompt SHA256 groups, shuffle with Python random.Random(seed), split groups 60/20/20 by floor; remaining groups test','rows':len(d),'groups':len(groups),'normalized_duplicate_rows':len(d)-len(groups),'counts':{k:int(v) for k,v in d.split.value_counts().items()},'python_version':sys.version.split()[0],'pandas_version':pd.__version__,'numpy_version':np.__version__,'models':models,'schema':{'sample_id':'question identifier; not an agent feature','task':'task name','question':'observable prompt text','scores':'hidden environment rewards; not agent input','recorded_costs':'historical estimated costs; not automatically known before choosing a model'},'limitations':['Whitespace deduplication does not detect semantic paraphrases.','Held-out performance is not used for pair selection.','Original benchmark IDs containing val/test are not this project split labels.','Actual cost currency and estimation rules need further source verification.','Oracle labels and model responses are excluded.','No final model pair or simulation cost is selected by this script.']}
    write_json(out/'dataset_info.json',metadata)
    modelrows=[[r['model'],f"{r['mean_score']:.2%}",f"{r['mean_recorded_cost']:.9g}",f"{r['cost_ratio_to_lowest_mean_cost']:.2f}"] for r in stats]
    candidate_names=[('mistralai/mistral-7b-chat','mistralai/mixtral-8x7b-chat'),('gpt-3.5-turbo-1106','gpt-4-1106-preview')]
    chosen=[]
    for a,b in candidate_names:
        item=next(p for p in pairs if p['a']==a and p['b']==b)
        chosen.append(item)
    pairrows=[[r['a']+' → '+r['b'],r['both_correct'],r['only_a_correct'],r['only_b_correct'],r['both_wrong'],f"{r['mean_score_gain_b_minus_a']*100:.2f}",f"{r['mean_cost_ratio_b_to_a']:.2f}"] for r in chosen]
    report='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HellaSwag 数据划分与训练集统计</title><style>body{font-family:"Microsoft YaHei",sans-serif;max-width:1200px;margin:32px auto;padding:0 24px;line-height:1.8;color:#17293a}h1{font-size:28px}h2{font-size:21px;margin-top:28px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #d9e0e7;padding:10px;text-align:left;vertical-align:top}th{background:#e8f0f6}tr:nth-child(even){background:#f7f9fb}.scroll{overflow:auto}code{font-family:Consolas,monospace}li{margin-bottom:6px}</style><h1>HellaSwag 数据划分与训练集统计</h1><p>本页根据用户提供的 RouterBench 0shot 实际数据生成。所有模型效果与成本统计均只使用训练集，未汇总验证集或测试集表现。未训练 DQN。</p><h2>一 数据已固定划分</h2>'''
    report+=html_table(['集合','用途','问题数'],[[k,{'train':'训练策略、比较候选模型','val':'调参、选择策略配置','test':'最终评价，暂不查看表现'}[k],metadata['counts'][k]] for k in ['train','val','test']])
    report+=f'<p>固定种子 {args.seed}，按规范化问题文本分组后随机划分。共有 {len(d):,} 条问题、{len(groups):,} 个组；仅做空白规范化，不声称已排除语义近似题。原始 ID 中的 val/test 是源基准标签，不等于本项目的数据划分。</p>'
    report+='<h2>二 11 个模型的训练集表现</h2><p>得分为 0/1，本表平均得分可解释为这批记录上的正确比例。成本保留源文件单位，尚未核实货币口径；为历史估算值，不是当前 API 报价。</p>'
    report+=html_table(['模型','训练集平均得分','平均记录成本','相对最低平均成本'],modelrows)
    report+='<h2>三 两组示例候选的互补性</h2><p>A 为本表中平均成本较低的一方，B 为较高的一方。下面两组用于帮助理解模型差异，并非最终组合。只 B 对越多，说明 B 有改善机会；但策略能否凭请求特征识别这些题，仍需验证。</p>'
    report+=html_table(['候选 A → B','都对','仅 A 对','仅 B 对','都错','得分净增百分点','平均成本倍数'],pairrows)
    report+='<h2>四 你现在可以做什么</h2><ol><li>看懂训练、验证、测试三者用途，固定这次划分，不根据最终结果反复重分。</li><li>与同学查看两组候选的质量与成本差异，初步确定一个组合。不要把“仅 B 对”的事后标签输入策略。</li><li>约定初版的固定仿真成本，例如 A=1、B=3；这是假设，不能直接称为真实价格。</li><li>用 5 个请求写一个手算例子，验证扣费、奖励、跳过和预算不足动作，然后再开发环境。</li></ol><h2>五 文件与复现</h2><p><code>train.jsonl / val.jsonl / test.jsonl</code> 是按问题拆分的数据，每行一个 JSON 对象；保留全部 11 个模型的分数和历史成本，未包含模型回答或 oracle 列。环境可读取 scores，但传给智能体的观测只能包含允许的请求特征和预算信息。</p><p><code>split_manifest.json</code> 保存问题和分组标签；<code>train_statistics.json</code> 保存训练集模型与组合统计；<code>dataset_info.json</code> 保存源文件哈希、版本、划分方法和限制。</p><p>依赖 Python 3.10+、pandas、numpy，无须 PyTorch 或 GPU。命令示例：</p><pre>python prepare_hellaswag.py --input "D:/Downloads/routerbench_0shot.pkl"</pre><p>本阶段仅完成数据准备与训练集描述统计。模型得分、回答、oracle 标签和调用后才可知的信息，不是决策前特征。数据许可与成本单位仍需进一步核查。</p></html>'
    (out/'HellaSwag_数据划分与模型统计.html').write_text(report,encoding='utf-8')
    for p in pairs:
        if sum(p[k] for k in ['both_correct','only_a_correct','only_b_correct','both_wrong'])!=len(tr):
            raise AssertionError('Pair counts do not reconcile')
    print(json.dumps({'counts':metadata['counts'],'rows':len(d),'groups':len(groups),'model_statistics_train_only':stats,'illustrative_pairs_train_only':chosen,'report':str(out/'HellaSwag_数据划分与模型统计.html')},ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
