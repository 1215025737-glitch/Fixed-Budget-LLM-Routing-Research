"""A small budget-constrained model-routing environment, standard library only."""
from copy import deepcopy
import math

MODEL_A = 'gpt-3.5-turbo-1106'
MODEL_B = 'gpt-4-1106-preview'
ACTION_NAMES = ('A', 'B', 'SKIP')


class BudgetRoutingEnv:
    """Actions: 0=A, 1=B, 2=skip. Costs are simulation units, not real prices.

    reset() returns (observation, info).
    step(action) returns (observation, reward, terminated, truncated, info).
    This is a Gymnasium-like interface with no Gymnasium dependency.
    Observation order: remaining budget ratio, remaining requests ratio,
    current prompt character length divided by 1000 (a fixed feature scale).
    """

    def __init__(self, records, budget=15, costs=(1, 10), models=(MODEL_A, MODEL_B)):
        if not records:
            raise ValueError('At least one question is required')
        if type(budget) is not int or budget < 0:
            raise ValueError('Budget must be a nonnegative integer')
        if len(costs) != 2 or any(type(c) is not int or c <= 0 for c in costs):
            raise ValueError('Two positive integer costs are required')
        if len(models) != 2 or models[0] == models[1]:
            raise ValueError('Two different models are required')
        self._records = deepcopy(list(records))
        for row in self._records:
            if not isinstance(row['question'], str):
                raise ValueError('Question must be text')
            for model in models:
                value = float(row['scores'][model])
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError('Scores must be finite numbers in [0, 1]')
        self.initial_budget = budget
        self.costs = tuple(costs) + (0,)
        self.models = tuple(models)
        self._has_reset = False

    def reset(self):
        self.budget = self.initial_budget
        self.position = 0
        self.total_reward = 0.0
        self.answered = 0
        self.ledger = []
        self._has_reset = True
        return self._observation(), self._info()

    @property
    def done(self):
        return self._has_reset and self.position == len(self._records)

    def action_mask(self):
        if not self._has_reset:
            raise RuntimeError('Call reset() first')
        # Terminal mask is safe to store in replay; no step is allowed after done.
        if self.done:
            return [False, False, True]
        return [self.budget >= self.costs[0], self.budget >= self.costs[1], True]

    def _observation(self):
        text_length = 0 if self.done else len(self._records[self.position]['question'])
        return (
            self.budget / max(self.initial_budget, 1),
            (len(self._records) - self.position) / len(self._records),
            text_length / 1000.0,
        )

    def _info(self):
        # No scores for unchosen models, answers, oracle labels or future prompts.
        return {
            'remaining_budget': self.budget,
            'remaining_requests': len(self._records) - self.position,
            'total_reward': self.total_reward,
            'action_mask': self.action_mask(),
        }

    def step(self, action):
        if not self._has_reset:
            raise RuntimeError('Call reset() first')
        if self.done:
            raise RuntimeError('Episode finished; call reset()')
        if type(action) is not int or not 0 <= action < 3:
            raise ValueError('Action must be integer 0=A, 1=B, or 2=skip')
        if not self.action_mask()[action]:
            raise ValueError('Insufficient budget; choose A if affordable, or skip')
        row = self._records[self.position]
        before = self.budget
        reward = 0.0 if action == 2 else float(row['scores'][self.models[action]])
        self.budget -= self.costs[action]
        self.total_reward += reward
        self.answered += int(action != 2)
        self.position += 1
        record = {
            'request_number': self.position,
            'sample_id': row['sample_id'],
            'action': ACTION_NAMES[action],
            'budget_before': before,
            'cost': self.costs[action],
            'budget_after': self.budget,
            'reward': reward,
            'total_reward': self.total_reward,
        }
        self.ledger.append(record)
        info = self._info()
        info['last_step'] = record.copy()
        return self._observation(), reward, self.done, False, info
