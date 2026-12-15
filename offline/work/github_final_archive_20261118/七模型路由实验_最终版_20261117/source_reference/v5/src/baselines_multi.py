"""Eleven frozen-design baselines. Standard library only; no environment access.

Every policy exposes reset(seed) and act(obs, policy_info) -> Python int.
Only public budget, remaining request count and action mask enter policy_info.
Static-mixture validation/tuning belongs to a later shared-evaluator integration.
"""
import json
import math
import random
from decimal import Decimal
from pathlib import Path


def _ticks(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Expected a finite half-unit number; bool is not accepted.')
    scaled = Decimal(str(value)) * 2
    if scaled != scaled.to_integral_value():
        raise ValueError('Only exact half-unit costs and budget are supported.')
    return int(scaled)


class BudgetPolicy:
    """All budget arithmetic is exact internally; public inputs use original units."""
    def __init__(self, costs):
        self.costs = tuple(costs)
        self._cost_ticks = tuple(_ticks(value) for value in self.costs)
        if len(self.costs) < 2 or any(c <= 0 for c in self._cost_ticks):
            raise ValueError('At least two positive model costs are required.')
        self.skip_action = len(self.costs)
        self.reset(0)

    def reset(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError('Seed must be a nonnegative Python int.')
        self._rng = random.Random(seed)

    def _available(self, info, reserve=False):
        if set(info) != {'remaining_budget', 'remaining_requests', 'action_mask'}:
            raise ValueError('Pass only the three documented policy_info fields.')
        budget = _ticks(info['remaining_budget'])
        remaining = info['remaining_requests']
        mask = info['action_mask']
        if budget < 0 or type(remaining) is not int or remaining < 0:
            raise ValueError('Invalid budget or remaining request count.')
        if (not isinstance(mask, (list, tuple)) or len(mask) != self.skip_action + 1
                or any(type(value) is not bool for value in mask) or not mask[-1]):
            raise ValueError('Expected a K+1 boolean mask with legal skip.')
        expected = [remaining > 0 and c <= budget for c in self._cost_ticks] + [True]
        if list(mask) != expected:
            raise ValueError('Mask disagrees with public cost/budget or terminal state.')
        affordable = tuple(i for i in range(self.skip_action) if mask[i])
        if reserve:
            minimum_reserve = max(remaining - 1, 0) * min(self._cost_ticks)
            reserved = tuple(i for i in affordable
                             if budget - self._cost_ticks[i] >= minimum_reserve)
            return reserved or affordable
        return affordable


class FixedModelPolicy(BudgetPolicy):
    """Selected model whenever affordable; otherwise skip, never fall back."""
    def __init__(self, costs, model_index):
        super().__init__(costs)
        if type(model_index) is not int or not 0 <= model_index < self.skip_action:
            raise ValueError('Invalid fixed model action.')
        self.model_index = model_index

    def act(self, obs, policy_info):
        available = self._available(policy_info)
        return self.model_index if self.model_index in available else self.skip_action


class UniformAffordablePolicy(BudgetPolicy):
    def act(self, obs, policy_info):
        available = self._available(policy_info)
        return self._rng.choice(available) if available else self.skip_action


class ReserveRandomPolicy(BudgetPolicy):
    def act(self, obs, policy_info):
        available = self._available(policy_info, reserve=True)
        return self._rng.choice(available) if available else self.skip_action


class StaticMixturePolicy(BudgetPolicy):
    """Fixed probabilities, restricted to reserve-feasible (or affordable) models."""
    def __init__(self, costs, probabilities):
        super().__init__(costs)
        if len(probabilities) != self.skip_action:
            raise ValueError('Expected one probability per model.')
        if any(type(p) not in (int, float) or not math.isfinite(p) or p < 0
               for p in probabilities):
            raise ValueError('Probabilities must be finite nonnegative numbers.')
        if not math.isclose(sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-9):
            raise ValueError('Probabilities must sum to one.')
        self.probabilities = tuple(float(p) for p in probabilities)

    def act(self, obs, policy_info):
        available = self._available(policy_info, reserve=True)
        if not available:
            return self.skip_action
        weights = [self.probabilities[i] for i in available]
        if sum(weights) == 0:
            return self._rng.choice(available)
        # random.choices normalizes the weights of this feasible subset.
        return self._rng.choices(available, weights=weights, k=1)[0]


class ReserveMeanGreedyPolicy(BudgetPolicy):
    def __init__(self, costs, training_means):
        super().__init__(costs)
        if len(training_means) != self.skip_action:
            raise ValueError('Expected one training mean per model.')
        if any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1
               for x in training_means):
            raise ValueError('Training means must be finite values in [0,1].')
        self.training_means = tuple(float(x) for x in training_means)

    def act(self, obs, policy_info):
        available = self._available(policy_info, reserve=True)
        if not available:
            return self.skip_action
        return max(available, key=lambda i: (
            self.training_means[i], -self._cost_ticks[i], -i))


def load_training_means(path, models):
    """Load the already prepared TRAIN-only aggregate, never per-question scores."""
    payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if payload.get('scope') != 'train only':
        raise ValueError('Training statistics must explicitly say train only.')
    rows = payload['models']
    if len(rows) != len(models):
        raise ValueError('Training model count mismatch.')
    if any(row['action'] != i or row['model'] != model
           for i, (row, model) in enumerate(zip(rows, models))):
        raise ValueError('Training statistics model order mismatch.')
    return tuple(row['mean_score'] for row in rows)


def baseline_names(model_count):
    return tuple(f'fixed_{i}' for i in range(model_count)) + (
        'uniform_affordable', 'reserve_random', 'static_mixture', 'reserve_mean_greedy')


def make_policy(name, config, *, training_means=None, probabilities=None):
    """Construct one of the 11 policies; frozen config is the model/cost authority."""
    costs = config['costs']
    count = len(config['models'])
    if (len(costs) != count or config['skip_action'] != count
            or config['action_dim'] != count + 1):
        raise ValueError('Config model/cost/action dimensions disagree.')
    if tuple(config['required_baselines']) != baseline_names(count):
        raise ValueError('Config baseline names/order disagree.')
    if name not in baseline_names(count):
        raise ValueError('Unknown baseline: ' + str(name))
    if name.startswith('fixed_'):
        return FixedModelPolicy(costs, int(name.split('_')[1]))
    if name == 'uniform_affordable':
        return UniformAffordablePolicy(costs)
    if name == 'reserve_random':
        return ReserveRandomPolicy(costs)
    if name == 'static_mixture':
        if probabilities is None:
            raise ValueError('Supply explicit candidate or frozen mixture probabilities.')
        return StaticMixturePolicy(costs, probabilities)
    if training_means is None:
        raise ValueError('Supply TRAIN-only mean scores for the greedy baseline.')
    return ReserveMeanGreedyPolicy(costs, training_means)
