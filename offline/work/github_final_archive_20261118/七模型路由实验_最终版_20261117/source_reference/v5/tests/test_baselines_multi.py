import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from baselines_multi import (FixedModelPolicy, UniformAffordablePolicy, ReserveRandomPolicy,
                            StaticMixturePolicy, ReserveMeanGreedyPolicy,
                            make_policy, load_training_means, baseline_names)

CFG = json.loads((ROOT / 'config_frozen.json').read_text(encoding='utf-8'))
COSTS = CFG['costs']
MEANS = load_training_means(ROOT / 'artifacts/protocol/training_means.json', CFG['models'])
OBS = (1.0, 1.0, 0.02)


def info(budget, remaining):
    return {'remaining_budget': budget, 'remaining_requests': remaining,
            'action_mask': [remaining > 0 and c <= budget for c in COSTS] + [True]}


class BaselineTests(unittest.TestCase):
    def test_exact_eleven_names(self):
        self.assertEqual(list(baseline_names(7)), CFG['required_baselines'])
        self.assertEqual(len(baseline_names(7)), 11)

    def test_fixed_no_fallback(self):
        self.assertEqual(FixedModelPolicy(COSTS, 6).act(OBS, info(14, 4)), 7)

    def test_half_unit_exact_affordability(self):
        policy = FixedModelPolicy(COSTS, 1)
        self.assertEqual(policy.act(OBS, info(1.5, 1)), 1)
        self.assertEqual(policy.act(OBS, info(1, 1)), 7)

    def test_all_policies_skip_when_no_model_affordable(self):
        for name in baseline_names(7):
            policy = make_policy(name, CFG, training_means=MEANS, probabilities=[1/7]*7)
            self.assertEqual(policy.act(OBS, info(0.5, 3)), 7)

    def test_uniform_does_not_randomly_skip(self):
        policy = UniformAffordablePolicy(COSTS)
        self.assertEqual({policy.act(OBS, info(1, 3)) for _ in range(20)}, {0})

    def test_random_reproducible_after_reset(self):
        for policy in [UniformAffordablePolicy(COSTS), ReserveRandomPolicy(COSTS),
                       StaticMixturePolicy(COSTS, [1/7]*7)]:
            policy.reset(42)
            first = [policy.act(OBS, info(300, 100)) for _ in range(30)]
            policy.reset(42)
            self.assertEqual(first, [policy.act(OBS, info(300, 100)) for _ in range(30)])

    def test_reserve_includes_current_request(self):
        # b=6,r=5 -> later reserve=4; actions 0 and 1 are feasible, cost 3 is not.
        policy = ReserveRandomPolicy(COSTS)
        actions = {policy.act(OBS, info(6, 5)) for _ in range(100)}
        self.assertEqual(actions, {0, 1})

    def test_reserve_falls_back_if_full_coverage_impossible(self):
        self.assertEqual(ReserveRandomPolicy(COSTS).act(OBS, info(1, 3)), 0)

    def test_mixture_restricts_probabilities_before_sampling(self):
        policy = StaticMixturePolicy(COSTS, [0.25, 0.75, 0, 0, 0, 0, 0])
        actions = [policy.act(OBS, info(6, 5)) for _ in range(4000)]
        self.assertTrue(set(actions) <= {0, 1})
        self.assertTrue(0.70 < actions.count(1) / len(actions) < 0.80)

    def test_mixture_zero_mass_fallback(self):
        policy = StaticMixturePolicy(COSTS, [0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(policy.act(OBS, info(1, 5)), 0)

    def test_one_hot_mixture_is_not_fixed(self):
        fixed = FixedModelPolicy(COSTS, 6)
        mixture = StaticMixturePolicy(COSTS, [0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(fixed.act(OBS, info(1, 3)), 7)
        self.assertEqual(mixture.act(OBS, info(1, 3)), 0)

    def test_greedy_uses_training_means_on_reserved_set(self):
        policy = ReserveMeanGreedyPolicy(COSTS, MEANS)
        self.assertEqual(policy.act(OBS, info(14, 4)), 3)
        self.assertEqual(policy.act(OBS, info(6, 5)), 1)

    def test_greedy_tie_breaks_cost_then_action_index(self):
        means = [0, 0, 0, 1, 1, 1, 0]
        self.assertEqual(ReserveMeanGreedyPolicy(COSTS, means).act(OBS, info(20, 1)), 3)

    def test_no_input_mutation(self):
        state = info(14, 4)
        before = copy.deepcopy(state)
        for name in baseline_names(7):
            make_policy(name, CFG, training_means=MEANS, probabilities=[1/7]*7).act(OBS, state)
        self.assertEqual(state, before)

    def test_rejects_hidden_fields_or_inconsistent_mask(self):
        policy = UniformAffordablePolicy(COSTS)
        leaked = info(14, 4)
        leaked['scores'] = {'hidden': 1}
        with self.assertRaises(ValueError):
            policy.act(OBS, leaked)
        broken = info(1, 4)
        broken['action_mask'][6] = True
        with self.assertRaises(ValueError):
            policy.act(OBS, broken)

    def test_rejects_invalid_costs_weights_and_means(self):
        for cost in [True, 0, -1, 1.1, float('nan')]:
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                FixedModelPolicy([1, cost], 0)
        for probabilities in [[0]*7, [1]*7, [float('nan')]+[0]*6]:
            with self.assertRaises(ValueError):
                StaticMixturePolicy(COSTS, probabilities)
        with self.assertRaises(ValueError):
            ReserveMeanGreedyPolicy(COSTS, [1]*6)

    def test_factory_requires_explicit_mixture_and_train_means(self):
        with self.assertRaises(ValueError): make_policy('static_mixture', CFG)
        with self.assertRaises(ValueError): make_policy('reserve_mean_greedy', CFG)

    def test_training_statistics_source_and_order(self):
        original = json.loads((ROOT/'artifacts/protocol/training_means.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'stats.json'
            payload = copy.deepcopy(original)
            payload['scope'] = 'test only'
            path.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaises(ValueError): load_training_means(path, CFG['models'])
            payload = copy.deepcopy(original)
            payload['models'].reverse()
            path.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaises(ValueError): load_training_means(path, CFG['models'])

    def test_budget_only_walk_and_reserve_coverage(self):
        # This is a budget invariant check, not a reward simulator or benchmark evaluation.
        for name in baseline_names(7):
            with self.subTest(name=name):
                policy = make_policy(name, CFG, training_means=MEANS, probabilities=[1/7]*7)
                for seed in [0, 1, 2]:
                    policy.reset(seed)
                    budget, answered = 300, 0
                    for remaining in range(100, 0, -1):
                        action = policy.act(OBS, info(budget, remaining))
                        if action != 7:
                            budget -= COSTS[action]
                            answered += 1
                        self.assertGreaterEqual(budget, 0)
                    if name in {'reserve_random','static_mixture','reserve_mean_greedy'}:
                        self.assertEqual(answered, 100)
                    if name == 'fixed_6':self.assertEqual(answered, 6)
                    if name == 'fixed_1':
                        self.assertEqual(answered, 100)
                        self.assertEqual(budget, 150)

    def test_terminal_state_is_safe_skip(self):
        for name in baseline_names(7):
            policy = make_policy(name, CFG, training_means=MEANS, probabilities=[1/7]*7)
            self.assertEqual(policy.act((0.5, 0, 0), info(150, 0)), 7)


if __name__ == '__main__':
    unittest.main()
