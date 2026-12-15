"""Describe frozen TRAIN data only; never train/select policies or read val/test scores."""
from pathlib import Path
from collections import Counter
from datetime import datetime
import argparse
import html
import json
import math
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from protocol_lib import digest, load_json, validate_config, validate_approvals

LABELS = ['Mistral 7B', 'WizardLM', 'Mixtral', 'Yi-34B', 'Claude Instant', 'GPT-3.5', 'GPT-4']


def analyze(root=ROOT):
    root = Path(root)
    cfg_path = root / 'config_frozen.json'
    cfg = load_json(cfg_path)
    validate_config(cfg)
    validate_approvals(cfg, load_json(root / 'agreements.json'))
    protocol = load_json(root / 'artifacts/protocol/protocol_manifest.json')
    if digest(cfg_path.read_bytes()) != protocol['config_sha256']:
        raise ValueError('Frozen config hash mismatch.')
    raw = (root / 'data/train.jsonl').read_bytes()
    if digest(raw) != protocol['source_sha256']['train']:
        raise ValueError('Training data hash mismatch.')
    records = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
    n = len(records)
    if n != 6025 or len(cfg['models']) != 7:
        raise ValueError('This report expects the frozen seven-model, 6025-row training set.')
    ids = [str(row['sample_id']) for row in records]
    if len(set(ids)) != n:
        raise ValueError('Duplicate training sample IDs.')
    if any(not isinstance(row['question'], str) for row in records):
        raise ValueError('All prompts must be text.')
    scores = [[row['scores'][model] for model in cfg['models']] for row in records]
    if any(type(v) not in (int, float) or v not in (0, 1) for row in scores for v in row):
        raise ValueError('Expected finite binary HellaSwag rewards.')
    correct_counts = [sum(int(row[a]) for row in scores) for a in range(7)]
    models = [{'action': a, 'label': LABELS[a], 'model': model,
               'simulation_cost': cfg['costs'][a], 'correct': correct_counts[a],
               'accuracy': correct_counts[a] / n}
              for a, model in enumerate(cfg['models'])]
    pairs = []
    for a in range(7):
        for b in range(a + 1, 7):
            cells = Counter((int(row[a]), int(row[b])) for row in scores)
            pair = {'action_a': a, 'action_b': b,
                    'a_correct_b_wrong': cells[(1, 0)], 'a_wrong_b_correct': cells[(0, 1)],
                    'both_correct': cells[(1, 1)], 'both_wrong': cells[(0, 0)]}
            if (sum(cells.values()) != n or cells[(1, 0)] + cells[(1, 1)] != correct_counts[a]
                    or cells[(0, 1)] + cells[(1, 1)] != correct_counts[b]):
                raise ValueError('Pairwise cross-check failed.')
            pairs.append(pair)
    lengths = [len(row['question']) for row in records]
    cuts = statistics.quantiles(lengths, n=4, method='inclusive')
    bounds = [-math.inf] + cuts + [math.inf]
    bins = []
    for k in range(4):
        indices = [i for i, length in enumerate(lengths) if bounds[k] < length <= bounds[k + 1]]
        counts = [sum(int(scores[i][a]) for i in indices) for a in range(7)]
        low = None if k == 0 else bounds[k]
        high = None if k == 3 else bounds[k + 1]
        bins.append({'bin': k + 1, 'lower_exclusive': low, 'upper_inclusive': high,
                     'n': len(indices), 'correct_by_action': counts,
                     'accuracy_by_action': [c / len(indices) for c in counts] if indices else [None] * 7})
    if (sum(b['n'] for b in bins) != n
            or any(sum(b['correct_by_action'][a] for b in bins) != correct_counts[a] for a in range(7))):
        raise ValueError('Length-bin cross-check failed.')
    any_correct = sum(any(row) for row in scores)
    return {'scope': 'training_split_only_descriptive_not_policy_evaluation', 'n': n,
            'config_sha256': protocol['config_sha256'], 'source_sha256': digest(raw),
            'models': models, 'pairs': pairs, 'full_prompt_character_quartiles': cuts,
            'length_bins': bins, 'at_least_one_correct': any_correct,
            'all_wrong': n - any_correct, 'all_correct': sum(all(row) for row in scores),
            'score_access': 'Offline descriptive analysis only; hidden score labels are never policy features.',
            'limits': ['No validation/test score files opened.',
                       'Length groups are descriptive training-set quartiles, not frozen policy thresholds.',
                       'Marginal accuracies do not enforce the per-episode budget.',
                       'Complementarity does not prove predictable routing gains or DQN superiority.',
                       'At-least-one-correct is hindsight label access, not an implementable routing score.']}


def pct(value):
    return '—' if value is None else f'{value:.2%}'


def table(headers, rows):
    esc = lambda value: html.escape(str(value))
    return ('<table><thead><tr>' + ''.join('<th>' + esc(v) + '</th>' for v in headers)
            + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + esc(v) + '</td>' for v in row)
                                               + '</tr>' for row in rows) + '</tbody></table>')


def write_report(result, output):
    output = Path(output)
    if output.exists():
        raise ValueError('Output exists. Choose another --output; old reports are preserved.')
    overview = table(['动作', '模型', '仿真成本', '答对数 / 6025', '训练集正确率'], [
        [m['action'], m['model'], m['simulation_cost'], m['correct'], pct(m['accuracy'])]
        for m in result['models']])
    pair_table = table(['模型 A', '模型 B', 'A对、B错', 'A错、B对', '都对', '都错'], [
        [LABELS[p['action_a']], LABELS[p['action_b']], p['a_correct_b_wrong'],
         p['a_wrong_b_correct'], p['both_correct'], p['both_wrong']]
        for p in result['pairs']])
    bins = []
    for item in result['length_bins']:
        low, high = item['lower_exclusive'], item['upper_inclusive']
        interval = (f'≤ {high:g}' if low is None else f'> {low:g}' if high is None else f'{low:g} < 长度 ≤ {high:g}')
        bins.append([interval, item['n']] + [pct(v) for v in item['accuracy_by_action']])
    bins_table = table(['完整题目字符数', '题数'] + LABELS, bins)
    report = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>七模型训练集探索分析</title><style>
body{{font-family:"Microsoft YaHei",sans-serif;margin:32px auto;padding:0 24px;max-width:1250px;line-height:1.8;color:#213348}}
h1,h2{{line-height:1.4}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}}
th,td{{border:1px solid #cdd7e3;padding:8px;text-align:left}}th{{background:#e9f0f7}}
.note{{padding:16px;background:#fff3d2}}.scroll{{overflow-x:auto}}small{{overflow-wrap:anywhere;color:#566779}}</style>
<h1>七模型训练集探索分析</h1>
<p class="note">仅分析 6025 条训练记录。这是已观察到的数据特征，不是策略测试成绩，也没有运行 DQN。</p>
<h2>当前最有用的发现</h2>
<ul><li>Yi 总体正确率为 73.38%，Claude Instant 为 58.06%，两者仿真成本都是 4。
但有 666 题 Claude Instant 对、Yi 错；另有 1589 题 Yi 对、Claude Instant 错。模型存在互补。</li>
<li>按训练集完整题目长度的四分位点分组，≤550 字符的一组有 1508 题：
Claude Instant 正确率 63.13%，Yi 为 57.82%。&gt;1138 字符的一组有 1496 题：
Yi 为 84.02%，Claude Instant 为 56.95%。长度是值得检验的可观测线索。</li>
<li>这些统计支持继续按已冻结的三个状态特征开展实验，但不能证明 DQN 一定能学到规律。
最终仍比较同一测试清单、预算和评价器下的 11 个基准与 DQN。</li></ul>
<h2>1. 各模型训练集表现</h2>{overview}
<p>上表是假设每题均调用该模型时的边际正确率，不受每回合 300 预算限制。
例如 GPT-4 成本 50，每回合预算只能覆盖 6 题，不能把 84.23% 直接当作固定 GPT-4 策略的主指标。</p>
<h2>2. 题目长度分组</h2><div class="scroll">{bins_table}</div>
<p>长度使用与第三个状态特征相同的完整 question 字符数，包括题干、选项和指令。
分界点 550、1004、1138 仅用于描述训练数据；相同长度不会拆到不同组，所以各组题数略有差异。
长题不必然更难，组间差异可能来自题目构成；不能解释为长度导致正确率变化。</p>
<h2>3. 两两互补性</h2><div class="scroll">{pair_table}</div>
<p>七模型至少一个答对的训练题共 {result['at_least_one_correct']} 题，全部答错共 {result['all_wrong']} 题。
“至少一个答对”利用了事后全部得分标签，未施加预算约束，不能作为可实现的路由成绩或公平基准。</p>
<h2>4. 后续实验如何使用这些发现</h2>
<p>保留全部七个模型和现有基准配置。让同学在训练与验证阶段检查策略是否合理利用长度、剩余预算和剩余题数；
测试集用于最终评价。此报告不新增规则、不改变混合候选、不修改 A01—A07，也不预先规定 DQN 应该胜出。</p>
<small>训练文件 SHA256：{result['source_sha256']}<br>配置 SHA256：{result['config_sha256']}</small></html>'''
    # Guard the explanatory figures against accidental reuse with a different dataset.
    pair = next(p for p in result['pairs'] if p['action_a'] == 3 and p['action_b'] == 4)
    if (pair['a_wrong_b_correct'] != 666 or pair['a_correct_b_wrong'] != 1589
            or result['full_prompt_character_quartiles'] != [550, 1004, 1138]):
        raise ValueError('Report narrative needs review for this changed training dataset.')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'training_analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / '训练集分析报告.html').write_text(report, encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/training_analysis_v1', help='New directory; relative to project root or absolute.')
    args = parser.parse_args(argv)
    try:
        result = analyze()
        target = ROOT / args.output
        write_report(result, target)
        print('Training analysis complete: 6025 records, 7 models, 21 pairs, 4 length groups.')
        print('Report:', target / '训练集分析报告.html')
        print('No val/test scores read; no policy evaluation; config and A07 unchanged.')
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print('ERROR:', str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
