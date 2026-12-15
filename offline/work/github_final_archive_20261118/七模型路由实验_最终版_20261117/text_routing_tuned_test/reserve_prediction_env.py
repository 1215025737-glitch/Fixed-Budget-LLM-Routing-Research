"""Apply the text rule's budget reserve to a ten-feature DQN's action mask."""
from statistics import mean

from src.prediction_routing_env import PredictionRoutingEnv
from tools.protocol_lib import to_half_ticks


class ReservePredictionRoutingEnv(PredictionRoutingEnv):
    def __init__(self, config, rows, predictions):
        super().__init__(rows, config["models"], config["costs"], config["budget"], predictions)
        self._public_cost_ticks = tuple(map(to_half_ticks, config["costs"]))
        self._min_ticks = min(self._public_cost_ticks)
        self._decision_mask = None

    def _reserve_info(self, info):
        affordable = info["action_mask"][:-1]
        remaining = info["remaining_requests"]
        budget_ticks = to_half_ticks(info["remaining_budget"])
        reserve = max(remaining - 1, 0) * self._min_ticks
        reserved = [
            allowed and budget_ticks - cost >= reserve
            for allowed, cost in zip(affordable, self._public_cost_ticks, strict=True)
        ]
        # With no reservable action, use the affordable set. Skip if it is empty.
        self._decision_mask = tuple((reserved if any(reserved) else affordable) + [not any(affordable)])
        return {**info, "action_mask": list(self._decision_mask)}

    def action_mask(self):
        if self._decision_mask is None:
            return super().action_mask()
        return list(self._decision_mask)

    def reset(self):
        obs, info = super().reset()
        return obs, self._reserve_info(info)

    def step(self, action):
        if (
            self._decision_mask is not None
            and type(action) is int
            and 0 <= action <= self.skip_action
            and not self._decision_mask[action]
        ):
            raise ValueError(f"Action {action} is excluded by the budget reserve")
        obs, reward, done, truncated, info = super().step(action)
        return obs, reward, done, truncated, self._reserve_info(info)


def validate_reserve(agent, val, manifest):
    results = []
    for episode in manifest["episodes"]:
        rows = [val.records_by_id[sample_id] for sample_id in episode["sample_ids"]]
        env = ReservePredictionRoutingEnv(agent.config, rows, val.predictions_by_id)
        obs, info = env.reset()
        while not env.done:
            action = agent.act(obs, info["action_mask"], epsilon=0.0)
            obs, _, _, _, info = env.step(action)
        spent = sum(step["cost"] for step in env.ledger)
        answered = sum(step["model_id"] is not None for step in env.ledger)
        if spent + info["remaining_budget"] != agent.config["budget"] or answered != len(rows):
            raise RuntimeError("Unexpected validation spending or a skipped request")
        results.append({
            "episode_id": episode["episode_id"], "total_reward": info["total_reward"],
            "spent_cost": spent, "coverage": answered / len(rows),
        })
    return {
        "mean_reward_per_request": mean(row["total_reward"] for row in results) / agent.config["episode_length"],
        "mean_spent_cost": mean(row["spent_cost"] for row in results),
        "mean_coverage": mean(row["coverage"] for row in results),
        "episode_results": results,
    }

