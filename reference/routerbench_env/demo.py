"""Run the five-question hand-calculation example. No third-party packages."""
from pathlib import Path
import json
from budget_env import BudgetRoutingEnv


def main():
    rows = json.loads((Path(__file__).parent / 'sample_5.json').read_text(encoding='utf-8'))
    env = BudgetRoutingEnv(rows, budget=15, costs=(1, 10))
    obs, info = env.reset()
    print('动作：0=A（成本1），1=B（成本10），2=跳过（成本0）')
    print('初始预算15，使用训练集的5道真实问题；得分来自已有评测。')
    print()
    print('题号  动作    预算变化     本题得分  累计得分')
    for i, action in enumerate([0, 1, 0, 0, 0]):
        if i == 2:
            snapshot = (env.budget, env.position, env.total_reward)
            try:
                env.step(1)
            except ValueError:
                assert snapshot == (env.budget, env.position, env.total_reward)
                print('第3题尝试B：预算不足，未扣费，也未跳到下一题；改选A。')
        obs, reward, terminated, truncated, info = env.step(action)
        r = info['last_step']
        print(f"{r['request_number']:>2}    {r['action']:<4}    {r['budget_before']:>2} -> {r['budget_after']:<2}      {reward:.0f}         {r['total_reward']:.0f}")
    print()
    print(f'最终预算：{env.budget}；累计得分：{env.total_reward:.0f}；回答：{env.answered}/5；回合结束：{terminated}')
    print('累计得分取决于实际选中模型的记录得分，不能仅由预算推断。')


if __name__ == '__main__':
    main()
