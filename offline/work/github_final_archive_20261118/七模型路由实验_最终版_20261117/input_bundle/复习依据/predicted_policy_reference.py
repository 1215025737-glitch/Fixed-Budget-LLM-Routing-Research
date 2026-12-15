"""Reference deterministic budget rule for the NEW ten-feature environment.

This does not run the environment or load predictions. B must join validated
prediction records to observations before calling act(). Lambda is in reward
per original public cost unit. No factual reward labels enter this interface.
"""
import math
from decimal import Decimal


def ticks(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Expected a finite public cost/budget.')
    v = Decimal(str(value))*2
    if v != v.to_integral_value():
        raise ValueError('Only exact half-unit amounts are supported.')
    return int(v)


class PredictedReserveRule:
    def __init__(self, costs, cost_penalty):
        self.costs = tuple(costs)
        self.cost_ticks = tuple(ticks(c) for c in costs)
        if len(costs) != 7 or any(c <= 0 for c in self.cost_ticks):
            raise ValueError('Expected seven positive costs in frozen action order.')
        if type(cost_penalty) not in (int,float) or not math.isfinite(cost_penalty) or cost_penalty < 0:
            raise ValueError('Cost penalty must be finite and nonnegative.')
        self.cost_penalty = cost_penalty

    def reset(self, seed):
        pass  # Deterministic: do not repeat this method under three artificial seeds.

    def act(self, obs, info):
        if len(obs) != 10 or set(info) != {'remaining_budget','remaining_requests','action_mask'}:
            raise ValueError('Use the documented ten-feature observation and public policy_info.')
        p = obs[3:10]
        if any(type(v) not in (int,float) or not math.isfinite(v) or not 0 <= v <= 1 for v in p):
            raise ValueError('Expected seven finite probability estimates.')
        budget = ticks(info['remaining_budget'])
        remaining = info['remaining_requests']
        if type(remaining) is not int or remaining < 0 or budget < 0:
            raise ValueError('Invalid public remaining budget or request count.')
        mask = info['action_mask']
        expected = [remaining > 0 and c <= budget for c in self.cost_ticks] + [True]
        if list(mask) != expected or any(type(v) is not bool for v in mask):
            raise ValueError('Action mask and public budget disagree.')
        affordable = [i for i in range(7) if mask[i]]
        if not affordable:
            return 7
        reserve = max(remaining - 1,0)*min(self.cost_ticks)
        available = [i for i in affordable if budget-self.cost_ticks[i] >= reserve] or affordable
        return max(available,key=lambda i:(p[i]-self.cost_penalty*self.costs[i],-self.cost_ticks[i],-i))
