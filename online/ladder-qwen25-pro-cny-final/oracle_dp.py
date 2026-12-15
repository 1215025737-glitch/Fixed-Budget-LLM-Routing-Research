"""Compute the exact offline reward upper bound for the replay's budget rules."""

from operator import index

import numpy as np


def _integer(value):
    try:
        return index(value)
    except TypeError as error:
        raise ValueError("Oracle DP requires exact integer rewards and token costs.") from error


def plan_episode(rows, budget):
    """Return the optimal action sequence, correct count, and charged tokens."""
    budget = _integer(budget)
    if budget < 0:
        raise ValueError("The episode budget must be nonnegative.")
    if not len(rows):
        return (), 0, 0

    skip = len(rows[0].rewards)
    charges = []
    transitions = []
    for row in rows:
        if not len(row.rewards) == len(row.fees) == len(row.upper_costs) == skip:
            raise ValueError("All rows must use the same ordered model pool.")
        values = [tuple(map(_integer, item))
                  for item in zip(row.rewards, row.fees, row.upper_costs, strict=True)]
        if any(reward not in (0, 1) or not 0 <= fee <= upper for reward, fee, upper in values):
            raise ValueError("Expected binary rewards and charges within each action's reservation.")
        transitions.append(values)
        charges.append(tuple(fee for _, fee, _ in values) + (0,))

    next_reward = np.zeros(budget + 1, dtype=np.int64)
    next_spend = np.zeros(budget + 1, dtype=np.int64)
    choices = np.full((len(rows), budget + 1), skip, dtype=np.int32)
    for request in range(len(rows) - 1, -1, -1):
        # Start with skip, which leaves the full remaining budget for the suffix.
        reward = next_reward.copy()
        spent = next_spend.copy()
        for action, (hit, fee, reserve) in enumerate(transitions[request]):
            if reserve > budget:
                continue
            legal = slice(reserve, budget + 1)
            after_charge = slice(reserve - fee, budget + 1 - fee)
            model_reward = hit + next_reward[after_charge]
            model_spent = fee + next_spend[after_charge]
            legal_rewards = reward[legal]
            legal_spend = spent[legal]
            legal_choices = choices[request, legal]
            improve = (model_reward > legal_rewards) | (
                (model_reward == legal_rewards) & (model_spent < legal_spend)
            )
            legal_rewards[improve] = model_reward[improve]
            legal_spend[improve] = model_spent[improve]
            legal_choices[improve] = action
        next_reward, next_spend = reward, spent

    remaining = budget
    actions = []
    for request, costs in enumerate(charges):
        action = int(choices[request, remaining])
        actions.append(action)
        remaining -= costs[action]
    optimal_spend = int(next_spend[budget])
    if budget - remaining != optimal_spend:
        raise RuntimeError("Oracle reconstruction disagrees with the optimal charge.")
    return tuple(actions), int(next_reward[budget]), optimal_spend


def evaluate_oracle(env, rows):
    """Evaluate a budget-feasible, fully informed plan through the shared replay."""
    if not len(rows) or len(rows) % env.episode_length:
        raise ValueError("Oracle evaluation requires nonempty, complete replay episodes.")
    if any(len(row.rewards) != env.skip for row in rows):
        raise ValueError("Oracle rows must match the environment's model count.")

    actions = []
    optimum = spent = 0
    for start in range(0, len(rows), env.episode_length):
        episode = rows[start:start + env.episode_length]
        plan, correct, charge = plan_episode(episode, env.budget)
        actions.extend(plan)
        optimum += correct
        spent += charge

    decisions = iter(actions)
    metrics, trace = env.replay(rows, lambda _obs, _info, _rng: next(decisions))
    if (len(trace) != len(actions) or metrics["correct"] != optimum
            or metrics[env.spend_key] != spent):
        raise RuntimeError("Oracle plan and environment replay disagree.")
    return metrics, trace
