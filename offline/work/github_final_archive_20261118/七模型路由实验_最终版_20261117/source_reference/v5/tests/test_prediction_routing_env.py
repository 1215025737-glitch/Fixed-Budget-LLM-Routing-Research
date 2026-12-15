import json
from pathlib import Path
import unittest

from src.multi_model_env import MultiModelBudgetEnv, make_policy_info
from src.prediction_routing_env import PREDICTION_STATE_VERSION, PredictionRoutingEnv


ROOT = Path(__file__).resolve().parents[1]


class PredictionRoutingEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads((ROOT / "fixtures/manual_three_questions.json").read_bytes())
        cls.proposed = json.loads(
            (ROOT / "artifacts/text-routing/extension_config.proposed.json").read_bytes()
        )

    def inputs(self):
        return {key: self.fixture[key] for key in ("records", "models", "costs", "budget")}

    def predictions(self):
        return {
            "synthetic_2": [0.3] * 6 + [1.0],
            "synthetic_0": [0.5] * 7,
            "synthetic_1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0],
        }

    def test_obs_join_follows_episode_and_model_order(self):
        inputs = self.inputs()
        self.assertEqual(inputs["models"], self.proposed["models"])
        self.assertEqual(inputs["costs"], self.proposed["costs"])
        self.assertEqual(PREDICTION_STATE_VERSION, self.proposed["proposed_state_version"])

        baseline = MultiModelBudgetEnv(**inputs)
        predictions = self.predictions()
        env = PredictionRoutingEnv(**inputs, predictions_by_id=predictions)
        base_obs, base_info = baseline.reset()
        obs, info = env.reset()
        self.assertEqual(len(obs), self.proposed["state_dim"])
        self.assertEqual(len(info["action_mask"]), self.proposed["action_dim"])
        self.assertEqual(obs, base_obs + tuple(predictions["synthetic_0"]))
        self.assertEqual(info, base_info)

        pending_vectors = [tuple(predictions["synthetic_1"]), tuple(predictions["synthetic_2"]), (0.0,) * 7]
        for action, vector in zip(self.fixture["actions"], pending_vectors, strict=True):
            next_obs, *transition = env.step(action)
            expected_obs, *baseline_transition = baseline.step(action)
            self.assertEqual(next_obs, expected_obs + vector)
            self.assertEqual(transition, baseline_transition)
        self.assertTrue(env.done)
        self.assertEqual(env.ledger, baseline.ledger)

    def test_prediction_values_do_not_override_action_mask_or_reward(self):
        env = PredictionRoutingEnv(**self.inputs(), predictions_by_id=self.predictions())
        env.reset()
        obs, reward, _, _, info = env.step(2)
        self.assertEqual(reward, 1.0)
        self.assertEqual(obs[-1], 1.0)  # The next question gives GPT-4 the largest estimate.
        self.assertFalse(env.action_mask()[6])
        before = env.ledger.copy()
        with self.assertRaisesRegex(ValueError, "Insufficient budget"):
            env.step(6)
        self.assertEqual(env.ledger, before)
        self.assertEqual(env.action_mask(), info["action_mask"])
        obs, reward, _, _, info = env.step(0)
        self.assertEqual(obs[-7:], tuple(self.predictions()["synthetic_2"]))
        self.assertEqual(reward, 1.0)
        self.assertEqual(info["remaining_budget"], 2.0)

    def test_zero_budget_skips_to_end_and_reset_restores_observation(self):
        inputs = self.inputs() | {"budget": 0}
        env = PredictionRoutingEnv(**inputs, predictions_by_id=self.predictions())
        initial = env.reset()
        for index in range(3):
            obs, reward, terminated, truncated, info = env.step(env.skip_action)
            self.assertEqual(reward, 0)
            self.assertFalse(truncated)
            self.assertEqual(terminated, index == 2)
            self.assertEqual(info["remaining_requests"], 2 - index)
            self.assertEqual(info["remaining_budget"], 0)
            self.assertEqual(info["action_mask"], [False] * 7 + [True])
        self.assertEqual(obs, (0.0,) * 10)
        with self.assertRaises(RuntimeError):
            env.step(env.skip_action)
        self.assertEqual(env.reset(), initial)
        self.assertEqual(env.ledger, [])

    def test_policy_sees_only_public_info_and_cannot_mutate_prediction_input(self):
        predictions = self.predictions()
        env = PredictionRoutingEnv(**self.inputs(), predictions_by_id=predictions)
        predictions["synthetic_1"][0] = 1.0
        env.reset()
        obs, _, _, _, info = env.step(2)

        policy_info = make_policy_info(info)
        self.assertEqual(set(policy_info), {"remaining_budget", "remaining_requests", "action_mask"})
        self.assertEqual(obs[3], 0.1)
        policy_info["action_mask"][0] = False
        self.assertTrue(env.action_mask()[0])

    def test_missing_or_duplicate_ids_are_rejected(self):
        predictions = self.predictions()
        predictions.pop("synthetic_1")
        with self.assertRaisesRegex(ValueError, "Missing model predictions.*synthetic_1"):
            PredictionRoutingEnv(**self.inputs(), predictions_by_id=predictions)
        inputs = self.inputs()
        inputs["records"] = [inputs["records"][0]] * 2
        with self.assertRaisesRegex(ValueError, "Duplicate episode sample ID"):
            PredictionRoutingEnv(**inputs, predictions_by_id=self.predictions())

    def test_invalid_probability_vectors_are_rejected(self):
        invalid = [None, "1234567", [0.5] * 6, [0.5] * 8]
        invalid += [[0.5] * 6 + [value] for value in (
            True, float("nan"), float("inf"), -0.1, 1.1, "0.5"
        )]
        for values in invalid:
            with self.subTest(values=values):
                predictions = self.predictions() | {"synthetic_1": values}
                with self.assertRaisesRegex(ValueError, "seven finite probabilities"):
                    PredictionRoutingEnv(**self.inputs(), predictions_by_id=predictions)

    def test_state_requires_seven_models(self):
        inputs = self.inputs()
        inputs["models"] = inputs["models"][:6]
        inputs["costs"] = inputs["costs"][:6]
        with self.assertRaisesRegex(ValueError, "exactly seven models"):
            PredictionRoutingEnv(**inputs, predictions_by_id=self.predictions())


if __name__ == "__main__":
    unittest.main()
