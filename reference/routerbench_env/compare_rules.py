"""Compare three fixed policies on exactly the same requests and budget.

Default: python compare_rules.py
Another budget: python compare_rules.py --budget 20
Uses the standard library only; no real model or API is called.
"""
from pathlib import Path
import argparse
import hashlib
import json

from budget_env import BudgetRoutingEnv, MODEL_A, MODEL_B
from baselines import POLICIES


def load_records(path, limit):
    if limit <= 0:
        raise ValueError('limit must be positive')
    if path.suffix.lower() == '.jsonl':
        records = []
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
                if len(records) == limit:
                    break
        return records
    return json.loads(path.read_text(encoding='utf-8'))[:limit]


def evaluate_policy(records, budget, policy, costs=(1, 10)):
    env = BudgetRoutingEnv(records, budget=budget, costs=costs)
    obs, info = env.reset()
    done = False
    while not done:
        action = policy(obs, info, costs)
        obs, _, done, _, info = env.step(action)
    return {
        'total_reward': env.total_reward,
        'total_cost': env.initial_budget - env.budget,
        'remaining_budget': env.budget,
        'answered': env.answered,
        'total_requests': len(records),
        'coverage': env.answered / len(records),
        'trajectory': env.ledger,
    }


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', type=int, default=15)
    parser.add_argument('--data', type=Path, default=folder / 'sample_5.json')
    parser.add_argument('--limit', type=int, default=5)
    args = parser.parse_args()
    records = load_records(args.data, args.limit)
    if not records:
        raise ValueError('No requests loaded')
    results = []
    print(f'同一批 {len(records)} 道题；每种策略初始预算 {args.budget}；固定成本 A=1、B=10。')
    print('这里只比较已有记录，不调用真实模型，也不扣实际费用。')
    for key, name, policy in POLICIES:
        result = evaluate_policy(records, args.budget, policy)
        result.update({'policy': key, 'name': name})
        results.append(result)
        print(f'\n【{name}】')
        for row in result['trajectory']:
            print(f"第{row['request_number']}题 {row['action']:<4}  预算 {row['budget_before']:>2} -> {row['budget_after']:<2}  得分 {row['reward']:.0f}  累计 {row['total_reward']:.0f}")
    print('\n【汇总】')
    print('策略             累计得分  使用预算  剩余预算  回答题数  覆盖率')
    for r in results:
        print(f"{r['name']:<12} {r['total_reward']:>4.0f}      {r['total_cost']:>3}      {r['remaining_budget']:>3}      {r['answered']}/{r['total_requests']}    {r['coverage']:.0%}")
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    output = folder / f'rules_budget_{args.budget}_n_{len(records)}.json'
    payload = {
        'purpose': 'Fixed-policy correctness demonstration; not a final performance experiment',
        'data_file': str(args.data.resolve()),
        'data_sha256': digest,
        'request_ids': [r['sample_id'] for r in records],
        'budget': args.budget,
        'costs': {'A': 1, 'B': 10, 'skip': 0},
        'models': {'A': MODEL_A, 'B': MODEL_B},
        'results': results,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n完整记录已保存：{output.name}')
    print(f'本次 {len(records)} 题用于初步规则比较，不能据此认定某种策略总体最好。')


if __name__ == '__main__':
    main()
