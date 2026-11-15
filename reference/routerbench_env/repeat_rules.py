"""Repeat fixed rule comparisons on disjoint random TRAINING sequences.

Run in CMD / Anaconda Prompt: python repeat_rules.py
Python standard library only. No API, PyTorch or GPU required.
"""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import random
import statistics
import sys

from baselines import POLICIES
from budget_env import MODEL_A, MODEL_B
from compare_rules import evaluate_policy


def make_episodes(records, number, size, seed):
    if number < 2 or size < 1:
        raise ValueError('Use at least 2 episodes and at least 1 question per episode')
    if number * size > len(records):
        raise ValueError('Not enough questions for disjoint episodes')
    if len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Duplicate question IDs detected')
    if len({' '.join(r['question'].split()) for r in records}) != len(records):
        raise ValueError('Duplicate normalized prompts detected')
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[i*size:(i+1)*size] for i in range(number)]


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--requests', type=int, default=100)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--budgets', type=int, nargs='+', default=[100, 200, 500])
    args = parser.parse_args()
    if len(set(args.budgets)) != len(args.budgets) or any(b < 0 for b in args.budgets):
        raise ValueError('Budgets must be distinct nonnegative integers')
    data = folder.parent / 'routerbench_stage1' / 'train.jsonl'
    if not data.exists():
        raise FileNotFoundError(f'Training data not found: {data}')
    records = [json.loads(line) for line in data.read_text(encoding='utf-8').splitlines() if line.strip()]
    episodes = make_episodes(records, args.episodes, args.requests, args.seed)
    results = []
    aggregates = []
    for budget in args.budgets:
        for key, name, policy in POLICIES:
            group = []
            for i, episode in enumerate(episodes):
                r = evaluate_policy(episode, budget, policy)
                r['action_counts'] = dict(Counter(step['action'] for step in r['trajectory']))
                if r['total_cost'] > budget or len(r['trajectory']) != args.requests:
                    raise AssertionError('Invalid budget or episode length')
                if abs(sum(step['reward'] for step in r['trajectory']) - r['total_reward']) > 1e-10:
                    raise AssertionError('Reward sum mismatch')
                if sum(step['cost'] for step in r['trajectory']) != r['total_cost']:
                    raise AssertionError('Cost sum mismatch')
                r.update({'budget': budget, 'policy': key, 'name': name, 'episode': i+1})
                results.append(r)
                group.append(r)
            aggregates.append({
                'budget': budget, 'policy': key, 'name': name,
                'mean_score': statistics.mean(r['total_reward'] for r in group),
                'sample_sd_score': statistics.stdev(r['total_reward'] for r in group),
                'mean_cost': statistics.mean(r['total_cost'] for r in group),
                'mean_coverage': statistics.mean(r['coverage'] for r in group),
                'mean_a_calls': statistics.mean(r['action_counts'].get('A', 0) for r in group),
                'mean_b_calls': statistics.mean(r['action_counts'].get('B', 0) for r in group),
            })
    manifest = {
        'purpose': 'Exploratory fixed-policy comparisons on training data only',
        'data_file': str(data), 'data_sha256': hashlib.sha256(data.read_bytes()).hexdigest(),
        'seed': args.seed, 'python_version': sys.version.split()[0],
        'episodes': args.episodes, 'requests_per_episode': args.requests,
        'budgets': args.budgets, 'costs': {'A':1,'B':10,'skip':0},
        'models': {'A':MODEL_A,'B':MODEL_B},
        'sampling': 'Shuffle training rows once using random.Random(seed); form disjoint equal-size blocks; reuse identical blocks and order for every policy and budget',
        'episode_ids': [[r['sample_id'] for r in episode] for episode in episodes],
        'summary': aggregates, 'raw_results': results,
        'limitations': ['Training exploration only; not held-out generalization results.',
                       'Standard deviation describes variation across request batches, not DQN training seeds.',
                       'Rules ignore prompt content; the budget-aware rule spends surplus on earliest affordable upgrades.',
                       'Costs are fixed simulation units, not actual charges.'],
    }
    # Separate output folders prevent experiments with different settings overwriting each other.
    name = f"repeat_seed{args.seed}_e{args.episodes}_n{args.requests}_b{'-'.join(map(str,args.budgets))}"
    out = folder / name
    out.mkdir(exist_ok=True)
    (out / 'results.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    header = f'训练集：{args.episodes} 组互不重叠请求，每组 {args.requests} 题，随机种子 {args.seed}'
    lines = [header,'相同请求及顺序用于所有策略和预算；不使用验证集或测试集。',
             '得分为每组累计得分；标准差反映请求组间波动，不是训练种子波动。','']
    for budget in args.budgets:
        lines.append(f'【预算 {budget}】')
        lines.append('策略             平均得分 ± 标准差    平均使用预算    平均覆盖率')
        for r in aggregates:
            if r['budget'] == budget:
                lines.append(f"{r['name']}    {r['mean_score']:.2f} ± {r['sample_sd_score']:.2f}          {r['mean_cost']:.2f}          {r['mean_coverage']:.0%}")
        lines.append('')
    lines.extend(['这些是训练集探索结果，不代表最终测试效果。',
                  '预算感知规则只考虑剩余请求与预算，没有识别题目难度，也不是最优策略。',
                  f'原始轨迹和请求清单：{out / "results.json"}'])
    text = '\n'.join(lines)
    (out / 'summary.txt').write_text(text,encoding='utf-8-sig')
    # Convenience copy for a single, beginner-friendly notepad command.
    (folder / 'repeat_rules_summary.txt').write_text(text,encoding='utf-8-sig')
    print(text)
    print('\n简明汇总另存为 repeat_rules_summary.txt，可用记事本打开。')


if __name__ == '__main__':
    main()
