import json
import unittest
from itertools import islice
from pathlib import Path

from src.multi_model_env import MultiModelBudgetEnv, make_policy_info


ROOT = Path(__file__).resolve().parents[1]


def load_json(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8-sig"))


class MultiModelBudgetEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_json("fixtures/manual_three_questions.json")
        cls.config = load_json("config_frozen.json")

    def make_env(self, budget=None, records=None):
        return MultiModelBudgetEnv(
            records=self.fixture["records"] if records is None else records,
            models=self.config["models"],
            costs=self.config["costs"],
            budget=self.fixture["budget"] if budget is None else budget,
        )

    def test_three_question_trajectory(self):
        env = self.make_env()
        obs, info = env.reset()
        self.assertEqual(obs, (1.0, 1.0, 0.002))
        self.assertEqual(info["action_mask"], [True] * 6 + [False, True])
        self.assertEqual(env.skip_action, 7)
        self.assertIsNone(info["last_step"])

        for index, action in enumerate(self.fixture["actions"]):
            obs, reward, terminated, truncated, info = env.step(action)
            self.assertEqual(info["remaining_budget"], self.fixture["expected_budgets"][index])
            self.assertEqual(reward, self.fixture["expected_rewards"][index])
            self.assertEqual(info["remaining_requests"], 2 - index)
            self.assertEqual(terminated, index == 2)
            self.assertFalse(truncated)
            step = info["last_step"]
            self.assertEqual(set(step), {
                "request_index", "sample_id", "action_index", "model_id", "cost",
                "budget_before", "budget_after", "reward", "total_reward",
            })
            self.assertEqual(step["request_index"], index)
            self.assertEqual(step["sample_id"], self.fixture["records"][index]["sample_id"])
            self.assertEqual(step["action_index"], action)
            self.assertEqual(step["model_id"], self.config["models"][action])
            self.assertEqual(step["cost"], self.config["costs"][action])
            self.assertEqual(step["budget_before"] - step["cost"], step["budget_after"])
            self.assertEqual(step["reward"], reward)
            if index == 0:
                self.assertEqual(obs, (0.5, 2 / 3, 0.002))
        self.assertEqual(obs, (0.5 / 6, 0.0, 0.0))
        self.assertEqual(info["action_mask"], [False] * 7 + [True])
        self.assertEqual(info["total_reward"], 2.0)
        self.assertEqual(sum(step["cost"] for step in env.ledger), 5.5)

    def test_invalid_actions_leave_state_and_ledger_intact(self):
        env = self.make_env()
        self.assertRaises(RuntimeError, env.step, 0)
        initial = env.reset()
        self.assertRaises(ValueError, env.step, 6)
        self.assertEqual(env.ledger, [])
        self.assertEqual(env.action_mask(), initial[1]["action_mask"])

        env.step(2)
        for invalid in (True, 0.0, "0", None, -1, 8, 6):
            with self.subTest(action=invalid):
                self.assertRaises(ValueError, env.step, invalid)
                self.assertEqual(len(env.ledger), 1)
                self.assertEqual(env.ledger[0]["budget_after"], 3.0)
        obs, reward, terminated, truncated, info = env.step(0)
        self.assertEqual(obs, (2 / 6, 1 / 3, 0.002))
        self.assertEqual(reward, 1.0)
        self.assertEqual(info["last_step"]["request_index"], 1)
        self.assertEqual(info["last_step"]["budget_before"], 3.0)
        self.assertEqual(info["total_reward"], 2.0)

    def test_half_unit_boundary_and_small_budget_observation(self):
        env = self.make_env(budget=1.5)
        env.reset()
        self.assertTrue(env.action_mask()[1])
        obs, _, terminated, _, info = env.step(1)
        self.assertFalse(terminated)
        self.assertEqual(obs[0], 0.0)
        self.assertEqual(info["last_step"]["cost"], 1.5)
        self.assertEqual(info["remaining_budget"], 0.0)
        env = self.make_env(budget=1)
        env.reset()
        self.assertFalse(env.action_mask()[1])
        self.assertRaises(ValueError, env.step, 1)
        env = self.make_env(budget=0.5)
        self.assertEqual(env.reset()[0][0], 0.5)

    def test_skip_termination_and_reset(self):
        env = self.make_env(budget=0)
        initial = env.reset()
        for index in range(3):
            obs, reward, terminated, truncated, info = env.step(env.skip_action)
            self.assertEqual(info["remaining_requests"], 2 - index)
            self.assertEqual(info["action_mask"], [False] * 7 + [True])
            self.assertEqual(info["remaining_budget"], 0.0)
            self.assertEqual(reward, 0.0)
            self.assertEqual(info["last_step"]["cost"], 0.0)
            self.assertIsNone(info["last_step"]["model_id"])
            self.assertEqual(terminated, index == 2)
            self.assertFalse(truncated)
        self.assertEqual(obs, (0.0, 0.0, 0.0))
        self.assertRaises(RuntimeError, env.step, env.skip_action)
        self.assertEqual(env.reset(), initial)
        self.assertEqual(env.ledger, [])
        env = self.make_env()
        initial = env.reset()
        env.step(2)
        self.assertEqual(env.reset(), initial)
        self.assertEqual(env.ledger, [])

    def test_generic_model_order_uses_config_costs_and_scores(self):
        records = [{
            "sample_id": "example",
            "question": "长" * 1500,
            "scores": {"a": 0.25, "b": 0.75, "unused": None},
            "recorded_costs": {"a": 200, "b": 0},
        }]
        env = MultiModelBudgetEnv(records, ["b", "a"], [1.5, 1], 2.5)
        initial = env.reset()
        self.assertEqual(initial[0], (1.0, 1.0, 1.5))
        self.assertEqual(initial[1]["action_mask"], [True, True, True])
        self.assertEqual(env.skip_action, 2)
        _, reward, terminated, _, info = env.step(0)
        self.assertTrue(terminated)
        self.assertEqual(info["action_mask"], [False, False, True])
        self.assertEqual(reward, 0.75)
        self.assertEqual(info["remaining_budget"], 1.0)
        self.assertEqual(info["last_step"]["cost"], 1.5)
        self.assertEqual(info["last_step"]["model_id"], "b")

    def test_constructor_rejects_invalid_inputs(self):
        record = {"sample_id": "q", "question": "Q", "scores": {"a": 1}}
        defaults = {"records": [record], "models": ["a"], "costs": [1], "budget": 1}
        invalid_args = [
            {"records": []}, {"models": []}, {"models": ["a", "a"]},
            {"models": [None]}, {"costs": []}, {"costs": [0]}, {"costs": [-1]},
            {"budget": -1}, {"records": [{**record, "question": 5}]},
            {"records": [{**record, "scores": {}}]},
        ]
        for value in (True, float("nan"), float("inf"), 0.25, "1.5"):
            invalid_args.extend(({"costs": [value]}, {"budget": value}))
        for score in (-0.1, 1.1, float("nan"), float("inf"), "bad"):
            invalid_args.append({"records": [{**record, "scores": {"a": score}}]})
        for overrides in invalid_args:
            with self.subTest(overrides=overrides):
                self.assertRaises(ValueError, MultiModelBudgetEnv, **(defaults | overrides))

    def test_policy_boundary_and_log_copy(self):
        env = self.make_env()
        env.reset()
        obs, _, _, _, info = env.step(2)
        policy_info = make_policy_info(info)
        self.assertEqual(set(policy_info), {"remaining_budget", "remaining_requests", "action_mask"})
        self.assertTrue(all(type(value) is float for value in obs))
        policy_info["action_mask"][0] = False
        self.assertTrue(info["action_mask"][0])
        self.assertTrue(env.action_mask()[0])
        info["last_step"]["cost"] = 999
        self.assertEqual(env.ledger[0]["cost"], 3.0)

    def test_real_training_episode_is_reproducible(self):
        count = self.config["episode_length"]
        with (ROOT / "data/train.jsonl").open(encoding="utf-8-sig") as source:
            records = [json.loads(line) for line in islice(source, count)]
        self.assertEqual(len(records), 100)
        env = self.make_env(budget=self.config["budget"], records=records)
        runs = []
        for _ in range(2):
            _, info = env.reset()
            for index, row in enumerate(records):
                mask = make_policy_info(info)["action_mask"]
                action = next(
                    (i for i in reversed(range(env.skip_action)) if mask[i]),
                    env.skip_action,
                )
                _, reward, terminated, truncated, info = env.step(action)
                step = info["last_step"]
                self.assertEqual(step["sample_id"], row["sample_id"])
                expected = (
                    0.0 if action == env.skip_action
                    else float(row["scores"][self.config["models"][action]])
                )
                self.assertEqual(reward, expected)
                self.assertGreaterEqual(info["remaining_budget"], 0.0)
                self.assertEqual(terminated, index == count - 1)
                self.assertFalse(truncated)
            runs.append(env.ledger.copy())
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(len(env.ledger), count)
        self.assertEqual(sum(step["cost"] for step in env.ledger),
                         self.config["budget"] - info["remaining_budget"])
        self.assertEqual(sum(step["reward"] for step in env.ledger), info["total_reward"])
        self.assertTrue(any(step["model_id"] is None for step in env.ledger))
