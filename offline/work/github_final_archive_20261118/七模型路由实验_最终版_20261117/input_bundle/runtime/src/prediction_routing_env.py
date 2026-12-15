"""Join visible per-request predictions to the existing budget environment."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from src.multi_model_env import MultiModelBudgetEnv


PREDICTION_STATE_VERSION = "budget_progress_charlen_pred7_v1"
MODEL_COUNT = 7
TERMINAL_PREDICTIONS = (0.0,) * MODEL_COUNT


class PredictionRoutingEnv:
    """Return the v5 observation followed by seven model-ordered probabilities.

    The caller supplies predictions keyed by sample ID. Each vector follows the
    exact order of models, verified against the manifest before loading real data.
    Policies receive the usual make_policy_info projection of the returned info.
    """

    def __init__(
        self,
        records: Iterable[Mapping[str, Any]],
        models: Iterable[str],
        costs: Iterable[int | float],
        budget: int | float,
        predictions_by_id: Mapping[str, Sequence[int | float]],
    ) -> None:
        requests = tuple(records)
        self._base = MultiModelBudgetEnv(requests, models, costs, budget)
        if self._base.skip_action != MODEL_COUNT:
            raise ValueError("The ten-feature state requires exactly seven models")

        episode_predictions = []
        seen_ids = set()
        for record in requests:
            sample_id = str(record["sample_id"])
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate episode sample ID: {sample_id}")
            seen_ids.add(sample_id)
            if sample_id not in predictions_by_id:
                raise ValueError(f"Missing model predictions for sample ID: {sample_id}")

            values = predictions_by_id[sample_id]
            if (
                not isinstance(values, Sequence)
                or len(values) != MODEL_COUNT
                or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values)
            ):
                raise ValueError(f"Expected seven finite probabilities in [0, 1] for {sample_id}")
            episode_predictions.append(tuple(map(float, values)))

        self._predictions = tuple(episode_predictions)

    @property
    def done(self) -> bool:
        return self._base.done

    @property
    def ledger(self) -> list[dict[str, Any]]:
        return self._base.ledger

    @property
    def skip_action(self) -> int:
        return self._base.skip_action

    def action_mask(self) -> list[bool]:
        return self._base.action_mask()

    def reset(self) -> tuple[tuple[float, ...], dict[str, Any]]:
        obs, info = self._base.reset()
        return self._with_predictions(obs, info["remaining_requests"]), info

    def step(
        self, action: int
    ) -> tuple[tuple[float, ...], float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self._base.step(action)
        return (
            self._with_predictions(obs, info["remaining_requests"]),
            reward,
            terminated,
            truncated,
            info,
        )

    def _with_predictions(
        self, obs: tuple[float, float, float], remaining_requests: int
    ) -> tuple[float, ...]:
        if remaining_requests == 0:
            return obs + TERMINAL_PREDICTIONS
        index = len(self._predictions) - remaining_requests
        return obs + self._predictions[index]
