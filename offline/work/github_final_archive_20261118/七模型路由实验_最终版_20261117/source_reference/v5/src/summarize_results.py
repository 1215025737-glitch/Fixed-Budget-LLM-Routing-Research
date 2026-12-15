"""Audit shared-evaluator episode CSVs and summarize runs without reading score labels."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import argparse
import csv
import html
import json
import math
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from protocol_lib import digest, load_json, validate_config, validate_approvals, to_half_ticks

RANDOM_METHODS = {'uniform_affordable', 'reserve_random', 'static_mixture'}
INTEGER_FIELDS = {'training_seed', 'policy_seed', 'request_count', 'answered_count',
                  'skip_count'} | {f'action_{i}_count' for i in range(7)}
NUMBER_FIELDS = {'total_reward', 'reward_per_request', 'spent_cost',
                 'remaining_budget', 'coverage', 'score_per_answered'}
NULLABLE = {'training_seed', 'policy_seed', 'checkpoint_sha256', 'score_per_answered'}


def load_context(root=ROOT, split='test'):
    if split not in ('val', 'test'):
        raise ValueError('Only val or test summaries are supported.')
    root = Path(root).resolve()
    cfg_path = root / 'config_frozen.json'
    cfg = load_json(cfg_path)
    validate_config(cfg)
    agreements = load_json(root / 'agreements.json')
    validate_approvals(cfg, agreements)
    protocol_path = root / 'artifacts/protocol/protocol_manifest.json'
    protocol = load_json(protocol_path)
    config_hash = digest(cfg_path.read_bytes())
    if protocol['config_sha256'] != config_hash:
        raise ValueError('Frozen configuration differs from protocol.')
    manifest_path = protocol_path.parent / (split + '_episodes.json')
    manifest_hash = digest(manifest_path.read_bytes())
    if manifest_hash != protocol['files'][manifest_path.name]:
        raise ValueError('Episode manifest hash mismatch.')
    manifest = load_json(manifest_path)
    seed_key = 'validation_manifest_seed' if split == 'val' else 'test_manifest_seed'
    episodes = manifest['episodes']
    ids = [ep['episode_id'] for ep in episodes]
    samples = [sid for ep in episodes for sid in ep['sample_ids']]
    if (manifest['split'] != split or manifest['seed'] != cfg[seed_key]
            or manifest['source_sha256'] != protocol['source_sha256'][split]
            or manifest['episode_count'] != cfg['evaluation_episodes']
            or manifest['episode_length'] != cfg['episode_length']
            or len(ids) != cfg['evaluation_episodes'] or len(set(ids)) != len(ids)
            or any(not isinstance(eid, str) or not eid for eid in ids)
            or any(len(ep['sample_ids']) != cfg['episode_length'] for ep in episodes)
            or len(samples) != len(set(samples))):
        raise ValueError('Invalid or inconsistent episode manifest.')
    fields = load_json(root / 'interfaces/episode_result.schema.json')['required']
    return {'root': root, 'config': cfg, 'split': split, 'agreements': agreements,
            'config_sha256': config_hash, 'protocol_sha256': digest(protocol_path.read_bytes()),
            'manifest_sha256': manifest_hash, 'episode_ids': ids, 'fields': fields}


def expected_matrix(ctx):
    cfg = ctx['config']
    expected = set()
    for method in cfg['required_baselines'] + ['dqn']:
        seeds = (cfg['train_seeds'] if method == 'dqn' else
                 cfg['baseline_seeds'] if method in RANDOM_METHODS else [None])
        expected.update((method, seed, eid) for seed in seeds for eid in ctx['episode_ids'])
    return expected


def read_csv(path, fields):
    rows = []
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or set(headers) != set(fields):
            raise ValueError('CSV headers must match interfaces/episode_result.schema.json exactly.')
        for line, raw in enumerate(reader, 2):
            if None in raw or any(value is None for value in raw.values()):
                raise ValueError(f'CSV line {line}: wrong number of columns.')
            row = {}
            try:
                for key, value in raw.items():
                    if key in NULLABLE and value == '':
                        row[key] = None
                    elif key in INTEGER_FIELDS:
                        if not re.fullmatch(r'-?\d+', value):
                            raise ValueError('Expected integer: ' + key)
                        row[key] = int(value)
                    elif key in NUMBER_FIELDS:
                        row[key] = float(value)
                    else:
                        row[key] = value
            except ValueError as exc:
                raise ValueError(f'CSV line {line}: {exc}') from exc
            rows.append(row)
    return rows


def _int(value):
    return type(value) is int


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def validate_row(row, ctx):
    cfg = ctx['config']
    if set(row) != set(ctx['fields']):
        raise ValueError('Missing or extra episode fields.')
    for field in ('config_sha256', 'protocol_sha256', 'manifest_sha256'):
        if row[field] != ctx[field]:
            raise ValueError('Provenance mismatch: ' + field)
    method = row['method']
    if method not in cfg['required_baselines'] + ['dqn']:
        raise ValueError('Unknown method.')
    if row['episode_id'] not in ctx['episode_ids']:
        raise ValueError('Unknown episode ID.')
    training_seed, policy_seed = row['training_seed'], row['policy_seed']
    if method == 'dqn':
        if (not _int(training_seed) or training_seed not in cfg['train_seeds']
                or not _hash(row['checkpoint_sha256'])):
            raise ValueError('DQN requires a configured training seed and checkpoint SHA256.')
        seed = training_seed
    else:
        if training_seed is not None or row['checkpoint_sha256'] is not None:
            raise ValueError('Baselines must have null training seed and checkpoint.')
        seed = policy_seed if method in RANDOM_METHODS else None
    if method in RANDOM_METHODS:
        if not _int(policy_seed) or policy_seed not in cfg['baseline_seeds']:
            raise ValueError('Random baseline requires a configured policy seed.')
    elif policy_seed is not None and (not _int(policy_seed) or policy_seed != 0):
        raise ValueError('Greedy evaluation policy_seed must be null or dummy 0.')
    count_fields = ['request_count', 'answered_count', 'skip_count'] + [f'action_{i}_count' for i in range(7)]
    if any(not _int(row[f]) or row[f] < 0 for f in count_fields):
        raise ValueError('Counts must be nonnegative integers.')
    n, answered, skipped = (row[f] for f in ('request_count', 'answered_count', 'skip_count'))
    counts = [row[f'action_{i}_count'] for i in range(7)]
    if n != cfg['episode_length'] or answered + skipped != n or sum(counts) != answered:
        raise ValueError('Request, answer, skip or action counts disagree.')
    reward = row['total_reward']
    if not _finite(reward) or not 0 <= reward <= answered or int(reward) != reward:
        raise ValueError('HellaSwag reward must be an integer between 0 and answered_count.')
    spent, remaining = to_half_ticks(row['spent_cost']), to_half_ticks(row['remaining_budget'])
    costs = [to_half_ticks(c) for c in cfg['costs']]
    if (spent < 0 or remaining < 0 or spent + remaining != to_half_ticks(cfg['budget'])
            or spent != sum(c * count for c, count in zip(costs, counts))):
        raise ValueError('Costs disagree with model counts or public-unit budget.')
    for field, expected in [('reward_per_request', reward / n), ('coverage', answered / n)]:
        if (not _finite(row[field]) or not 0 <= row[field] <= 1
                or not math.isclose(row[field], expected, rel_tol=0, abs_tol=1e-6)):
            raise ValueError('Incorrect derived metric: ' + field)
    conditional = row['score_per_answered']
    if answered == 0:
        if conditional is not None:
            raise ValueError('No answers: score_per_answered must be null.')
    elif (not _finite(conditional) or not 0 <= conditional <= 1
          or not math.isclose(conditional, reward / answered, rel_tol=0, abs_tol=1e-6)):
        raise ValueError('Incorrect score_per_answered.')
    if method.startswith('fixed_'):
        action = int(method[6:])
        expected_count = min(n, to_half_ticks(cfg['budget']) // costs[action])
        if counts[action] != expected_count or answered != expected_count:
            raise ValueError('Fixed-model action counts violate affordable-else-skip rule.')
    if method in {'reserve_random', 'static_mixture', 'reserve_mean_greedy'}:
        if cfg['budget'] >= n * min(cfg['costs']) and answered != n:
            raise ValueError('Reserve policies must cover all requests under this budget.')
    if method == 'uniform_affordable' and skipped and remaining >= min(costs):
        raise ValueError('Uniform-affordable policy skipped despite affordable models.')
    return method, seed, row['episode_id']


def a07_issues(ctx, checkpoints):
    """Check recorded approvals only. This never modifies/creates approvals."""
    approval = ctx['agreements'].get('final_test_A07', {})
    issues = []
    if approval.get('confirmed_by_A') is not True or approval.get('confirmed_by_B') is not True:
        issues.append('A07 is not jointly confirmed.')
    for source, target in [('config_sha256', 'config_sha256'),
                           ('protocol_manifest_sha256', 'protocol_sha256')]:
        if approval.get(source) != ctx[target]:
            issues.append('A07 mismatch: ' + source)
    if not _hash(approval.get('mixture_weights_sha256')):
        issues.append('A07 has no valid mixture-weights hash.')
    entries = approval.get('checkpoints', [])
    if not isinstance(entries, list) or any(not isinstance(e, dict) for e in entries):
        issues.append('A07 checkpoints must be a list of objects.')
        entries = []
    mapping = {e.get('training_seed'): e.get('sha256') for e in entries
               if _int(e.get('training_seed'))}
    if (len(mapping) != len(entries) or set(mapping) != set(ctx['config']['train_seeds'])
            or any(not _hash(h) for h in mapping.values())):
        issues.append('A07 checkpoint list is missing, duplicated or invalid.')
    if any(mapping.get(seed) != value for seed, value in checkpoints.items()):
        issues.append('Episode checkpoint hashes differ from A07.')
    if not approval.get('confirmed_at'):
        issues.append('A07 confirmation time is missing.')
    return issues


def audit_rows(rows, ctx, partial=False):
    seen, grouped, checkpoints = set(), defaultdict(list), {}
    for index, row in enumerate(rows, 1):
        try:
            key = validate_row(row, ctx)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f'Result row {index}: {exc}') from exc
        if key in seen:
            raise ValueError('Duplicate method/seed/episode: ' + repr(key))
        seen.add(key)
        grouped[key[:2]].append(row)
        if row['method'] == 'dqn':
            seed, checkpoint = row['training_seed'], row['checkpoint_sha256']
            if seed in checkpoints and checkpoints[seed] != checkpoint:
                raise ValueError('Multiple checkpoints for the same DQN training seed.')
            checkpoints[seed] = checkpoint
    missing = expected_matrix(ctx) - seen
    issues = a07_issues(ctx, checkpoints) if ctx['split'] == 'test' else []
    if not partial and (missing or issues):
        raise ValueError(f'Final summary blocked: {len(missing)} missing rows; ' + '; '.join(issues)
                         + ' Use --partial for preliminary diagnostics only.')
    return {'status': 'preliminary' if partial else 'complete_' + ctx['split'],
            'split': ctx['split'], 'rows': len(rows), 'expected_rows': len(expected_matrix(ctx)),
            'missing_count': len(missing), 'missing': [list(k) for k in sorted(missing, key=repr)],
            'a07_issues': issues, 'run_groups': len(grouped),
            'config_sha256': ctx['config_sha256'], 'protocol_sha256': ctx['protocol_sha256'],
            'manifest_sha256': ctx['manifest_sha256'],
            'limits': ['Aggregate rows cannot prove actual question order, reward-label correctness, '
                       'state leakage absence or use of selected mixture weights.',
                       'Checkpoint and A07 hashes are compared as recorded; checkpoint/weights files '
                       'and original trajectories require separate verification.',
                       'Seed standard deviations are descriptive, not significance tests.']}, grouped


def summarize(grouped, cfg):
    runs, methods = [], []
    for (method, seed), rows in sorted(grouped.items(), key=lambda item: repr(item[0])):
        total_reward = sum(r['total_reward'] for r in rows)
        answered = sum(r['answered_count'] for r in rows)
        requests = sum(r['request_count'] for r in rows)
        runs.append({'method': method, 'seed': seed, 'episodes': len(rows),
                     'mean_total_reward': total_reward / len(rows),
                     'mean_reward_per_request': total_reward / requests,
                     'mean_spent_cost': sum(r['spent_cost'] for r in rows) / len(rows),
                     'coverage': answered / requests,
                     'pooled_score_per_answered': total_reward / answered if answered else None})
    for method in cfg['required_baselines'] + ['dqn']:
        selected = [run for run in runs if run['method'] == method]
        if not selected:
            continue
        values = [r['mean_reward_per_request'] for r in selected]
        all_rows = [r for (m, _), rows in grouped.items() if m == method for r in rows]
        answered = sum(r['answered_count'] for r in all_rows)
        methods.append({'method': method, 'runs': len(selected), 'episodes': len(all_rows),
                        'mean_reward_per_request': statistics.mean(values),
                        'std_across_run_means': statistics.stdev(values) if len(values) > 1 else None,
                        'seed_role': 'training_seed' if method == 'dqn' else
                                     'policy_seed' if method in RANDOM_METHODS else 'deterministic',
                        'mean_spent_cost': statistics.mean(r['mean_spent_cost'] for r in selected),
                        'mean_coverage': statistics.mean(r['coverage'] for r in selected),
                        'pooled_score_per_answered': (sum(r['total_reward'] for r in all_rows) / answered
                                                      if answered else None),
                        'mean_action_counts': [sum(r[f'action_{i}_count'] for r in all_rows) / len(all_rows)
                                               for i in range(7)]})
    return {'per_run': runs, 'per_method': methods}


def write_report(output, audit, summary):
    output = Path(output)
    if output.exists():
        raise ValueError('Output already exists; choose a new --output to preserve the old report.')
    output.mkdir(parents=True, exist_ok=False)
    for name, value in [('audit.json', audit), ('summary.json', summary)]:
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    def fmt(value):
        return '—' if value is None else f'{value:.4f}'
    body = ''.join('<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in [
        row['method'], row['runs'], row['episodes'], fmt(row['mean_reward_per_request']),
        fmt(row['std_across_run_means']), fmt(row['mean_spent_cost']),
        fmt(row['mean_coverage']), fmt(row['pooled_score_per_answered'])]) + '</tr>'
        for row in summary['per_method'])
    status = '初步核查：不可作为最终结论' if audit['status'] == 'preliminary' else (
        '测试结果汇总' if audit['split'] == 'test' else '验证集结果汇总：用于选择，不是最终测试成绩')
    warnings = '<li>缺少结果行：' + str(audit['missing_count']) + '</li>'
    warnings += ''.join('<li>' + html.escape(s) + '</li>' for s in audit['a07_issues'])
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>七模型路由结果核查</title><style>
body{{font-family:"Microsoft YaHei",sans-serif;margin:36px;line-height:1.7;color:#203047}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccd5df;padding:8px;text-align:left}}
th{{background:#eaf0f7}}.status{{padding:14px;background:#fff2ce}}small{{color:#536273}}</style>
<h1>七模型路由结果核查</h1><p class="status">{status}</p>
<p>数据划分：{audit['split']}；实际 {audit['rows']} 行 / 应有 {audit['expected_rows']} 行。</p>
<ul>{warnings}</ul><table><tr><th>方法</th><th>运行数</th><th>回合数</th>
<th>每到达请求平均得分</th><th>各次运行均值的标准差</th><th>每回合平均仿真费用</th>
<th>覆盖率</th><th>已回答题目的合并得分率</th></tr>{body}</table>
<p>标准差：DQN按训练种子计算，随机基准按策略种子计算；确定性基准不人为重复。</p>
<p>缺失结果不补零。主指标包含跳过题目；已回答得分率按总得分/总回答数计算。
初步模式中各运行可能未完成，均值不可直接用来宣布优劣。费用是仿真单位。</p>
<small>汇总表核对了清单版本和回合编号；实际逐题顺序、评分和混合概率需结合原始轨迹复核。
记录中的模型文件哈希与A07相符，不等于已重新读取模型文件验证。三种子标准差不代表显著性检验。</small></html>'''
    (output / 'comparison.html').write_text(page, encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--input', help='Episode CSV produced by the shared evaluator; relative to project root.')
    parser.add_argument('--partial', action='store_true', help='Preliminary diagnostics; never a final conclusion.')
    parser.add_argument('--output', help='New output directory, relative to project root or absolute.')
    args = parser.parse_args(argv)
    try:
        ctx = load_context(split=args.split)
        expected = expected_matrix(ctx)
        if args.check_only:
            if args.input or args.output or args.partial:
                raise ValueError('--check-only must not be combined with input/output/partial.')
            print('Frozen result-audit inputs OK.')
            print('Methods: 11 baselines + DQN; expected episode rows:', len(expected))
            print('Deterministic: 160; random baselines: 180; DQN: 60.')
            print('Costs:', ctx['config']['costs'], 'budget:', ctx['config']['budget'])
            print('CHECK ONLY: no result CSV or score labels read; no report or A07 changed.')
            return 0
        if not args.input:
            raise ValueError('Specify --input, or use --check-only while waiting for real results.')
        input_path = ROOT / args.input
        raw_hash = digest(input_path.read_bytes())
        rows = read_csv(input_path, ctx['fields'])
        audit, grouped = audit_rows(rows, ctx, args.partial)
        audit['input_csv_sha256'] = raw_hash
        output = ROOT / (args.output or ('results/analysis/' + datetime.now().strftime('%Y%m%d_%H%M%S')))
        write_report(output, audit, summarize(grouped, ctx['config']))
        print(audit['status'], 'rows:', audit['rows'], '/', audit['expected_rows'])
        print('Report:', output / 'comparison.html')
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print('ERROR:', str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
