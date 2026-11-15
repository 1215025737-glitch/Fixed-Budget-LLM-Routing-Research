import unittest
from budget_env import BudgetRoutingEnv, MODEL_A, MODEL_B


def rows():
    return [
        {'sample_id': str(i), 'question': 'Example question',
         'scores': {MODEL_A: a, MODEL_B: b}}
        for i, (a, b) in enumerate([(1, 0), (0, 1), (1, 0), (1, 1), (0, 1)])
    ]


class BudgetEnvironmentTests(unittest.TestCase):
    def test_manual_trajectory_and_chosen_rewards(self):
        env = BudgetRoutingEnv(rows())
        env.reset()
        rewards, budgets = [], []
        for a in [0, 1, 0, 2, 0]:
            _, r, done, truncated, _ = env.step(a)
            rewards.append(r)
            budgets.append(env.budget)
        self.assertEqual(budgets, [14, 4, 3, 3, 2])
        self.assertEqual(rewards, [1, 1, 1, 0, 0])
        self.assertEqual(env.total_reward, 3)
        self.assertEqual(env.answered, 4)
        self.assertTrue(done)
        self.assertFalse(truncated)

    def test_unaffordable_action_has_no_side_effects(self):
        env = BudgetRoutingEnv(rows(), budget=4)
        obs, info = env.reset()
        self.assertEqual(info['action_mask'], [True, False, True])
        with self.assertRaises(ValueError):
            env.step(1)
        self.assertEqual(env.budget, 4)
        self.assertEqual(env.position, 0)
        self.assertEqual(env.total_reward, 0)
        self.assertEqual(env.ledger, [])

    def test_zero_budget_can_skip_until_end(self):
        env = BudgetRoutingEnv(rows(), budget=0)
        _, info = env.reset()
        self.assertEqual(info['action_mask'], [False, False, True])
        for _ in rows():
            _, r, done, _, _ = env.step(2)
            self.assertEqual(r, 0)
        self.assertTrue(done)
        self.assertEqual(env.budget, 0)

    def test_exact_budget_and_reset(self):
        env = BudgetRoutingEnv(rows(), budget=10)
        env.reset()
        _, _, _, _, info = env.step(1)
        self.assertEqual(info['action_mask'], [False, False, True])
        env.reset()
        self.assertEqual(env.budget, 10)
        self.assertEqual(env.position, 0)
        self.assertEqual(env.total_reward, 0)
        self.assertEqual(env.ledger, [])

    def test_episode_boundary_and_observation(self):
        env = BudgetRoutingEnv(rows()[:1])
        with self.assertRaises(RuntimeError):
            env.step(0)
        obs, info = env.reset()
        self.assertEqual(len(obs), 3)
        self.assertNotIn('scores', info)
        obs, _, done, _, info = env.step(0)
        self.assertTrue(done)
        self.assertEqual(obs[1:], (0.0, 0.0))
        self.assertNotIn('scores', info['last_step'])
        with self.assertRaises(RuntimeError):
            env.step(2)


if __name__ == '__main__':
    unittest.main()
