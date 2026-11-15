"""Offline budget environment for a configurable ordered list of models."""

import math
from collections.abc import Iterable, Mapping
from typing import Any

from interfaces.contracts import PolicyInfo
from tools.protocol_lib import to_half_ticks


def make_policy_info(info: Mapping[str, Any]) -> PolicyInfo:
    """Expose only the runtime fields available before a policy chooses an action."""
    return {
        "remaining_budget": info["remaining_budget"],
        "remaining_requests": info["remaining_requests"],
        "action_mask": list(info["action_mask"]),
    }


class MultiModelBudgetEnv:
    """Process one request per legal step, including when the action is skip.

    Model actions follow the given order. The final action is always skip.
    Budgets are tracked in half-unit ticks and returned in public units.
    """

    def __init__(
        self,
        records: Iterable[Mapping[str, Any]],
        models: Iterable[str],
        costs: Iterable[int | float],
        budget: int | float,
    ) -> None:
        self.models = tuple(models)
        if not self.models or any(
            not isinstance(model, str) or not model for model in self.models
        ):
            raise ValueError("At least one nonempty model name is required")
        if len(set(self.models)) != len(self.models):
            raise ValueError("Model names must be unique")

        cost_ticks = tuple(to_half_ticks(cost) for cost in costs)
        if len(cost_ticks) != len(self.models) or any(cost <= 0 for cost in cost_ticks):
            raise ValueError("Each model must have one positive half-unit cost")
        self._initial_budget_ticks = to_half_ticks(budget)
        if self._initial_budget_ticks < 0:
            raise ValueError("Budget must be nonnegative")

        self.skip_action = len(self.models)
        self._cost_ticks = cost_ticks + (0,)
        requests = []
        for record in records:
            question = record.get("question")
            if not isinstance(question, str):
                raise ValueError("Question must be text")
            try:
                rewards = tuple(float(record["scores"][model]) for model in self.models)
                sample_id = record["sample_id"]
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Each record needs a sample ID and a score for each model") from exc
            if any(not math.isfinite(score) or not 0 <= score <= 1 for score in rewards):
                raise ValueError("Scores must be finite numbers in [0, 1]")
            requests.append((str(sample_id), len(question), rewards))
        if not requests:
            raise ValueError("At least one request is required")

        self._requests = tuple(requests)
        self._budget_ticks = self._initial_budget_ticks
        self._position = 0
        self._total_reward = 0.0
        self._has_reset = False
        self.ledger: list[dict[str, Any]] = []

    def reset(self) -> tuple[tuple[float, float, float], dict[str, Any]]:
        self._budget_ticks = self._initial_budget_ticks
        self._position = 0
        self._total_reward = 0.0
        self.ledger.clear()
        self._has_reset = True
        return self._observation(), self._info()

    @property
    def done(self) -> bool:
        return self._position == len(self._requests)

    def action_mask(self) -> list[bool]:
        if not self._has_reset:
            raise RuntimeError("Call reset() first")
        return [
            not self.done and self._budget_ticks >= cost
            for cost in self._cost_ticks[:-1]
        ] + [True]

    def step(
        self, action: int
    ) -> tuple[tuple[float, float, float], float, bool, bool, dict[str, Any]]:
        if not self._has_reset:
            raise RuntimeError("Call reset() first")
        if self.done:
            raise RuntimeError("Episode finished; call reset()")
        if type(action) is not int or not 0 <= action <= self.skip_action:
            raise ValueError(f"Action must be a Python int in [0, {self.skip_action}]")

        cost = self._cost_ticks[action]
        before = self._budget_ticks
        if cost > before:
            raise ValueError("Insufficient budget for the selected action")

        sample_id, _, rewards = self._requests[self._position]
        model_id = None if action == self.skip_action else self.models[action]
        reward = 0.0 if action == self.skip_action else rewards[action]
        self._budget_ticks -= cost
        self._total_reward += reward
        self.ledger.append({
            "request_index": self._position,
            "sample_id": sample_id,
            "action_index": action,
            "model_id": model_id,
            "cost": cost / 2,
            "budget_before": before / 2,
            "budget_after": self._budget_ticks / 2,
            "reward": reward,
            "total_reward": self._total_reward,
        })
        self._position += 1
        return self._observation(), reward, self.done, False, self._info()

    def _observation(self) -> tuple[float, float, float]:
        current_length = 0 if self.done else self._requests[self._position][1]
        # One public unit (two ticks) is the minimum denominator.
        return (
            self._budget_ticks / max(self._initial_budget_ticks, 2),
            (len(self._requests) - self._position) / len(self._requests),
            current_length / 1000,
        )

    def _info(self) -> dict[str, Any]:
        return {
            "remaining_budget": self._budget_ticks / 2,
            "remaining_requests": len(self._requests) - self._position,
            "total_reward": self._total_reward,
            "action_mask": self.action_mask(),
            "last_step": self.ledger[-1].copy() if self.ledger else None,
        }
