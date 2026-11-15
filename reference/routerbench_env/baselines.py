"""Three policies. They see observable state and budget, never answer scores."""


def cheap_first(observation, info, costs=(1, 10)):
    """Use A whenever affordable; otherwise skip."""
    return 0 if info['action_mask'][0] else 2


def expensive_first(observation, info, costs=(1, 10)):
    """Use B if affordable, else A if affordable, else skip."""
    mask = info['action_mask']
    if mask[1]:
        return 1
    return 0 if mask[0] else 2


def reserve_for_remaining(observation, info, costs=(1, 10)):
    """Use B only if A remains affordable for every later request.

    This is a simple budget-aware baseline, not an optimal routing algorithm.
    It does not try to predict which current question benefits from model B.
    If the starting budget covers A for every request, this rule preserves
    full coverage under the fixed-cost assumptions.
    """
    mask = info['action_mask']
    reserve = max(info['remaining_requests'] - 1, 0) * costs[0]
    if mask[1] and info['remaining_budget'] - costs[1] >= reserve:
        return 1
    return 0 if mask[0] else 2


POLICIES = (
    ('cheap_first', '便宜模型优先', cheap_first),
    ('expensive_first', '昂贵模型优先', expensive_first),
    ('reserve_for_remaining', '预算感知规则', reserve_for_remaining),
)
