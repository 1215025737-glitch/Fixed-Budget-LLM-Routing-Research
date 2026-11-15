import unittest
from baselines import POLICIES, reserve_for_remaining, expensive_first
from compare_rules import evaluate_policy
from budget_env import MODEL_A, MODEL_B


def fixture():
    values = [(1, 0), (0, 0), (1, 1), (0, 1), (1, 0)]
    return [{'sample_id':str(i),'question':'Question',
             'scores':{MODEL_A:a,MODEL_B:b}}
            for i,(a,b) in enumerate(values)]


class RuleTests(unittest.TestCase):
    def test_fixed_example_budget_twenty(self):
        expected = {
            'cheap_first': (3, 5, 5),
            'expensive_first': (0, 20, 2),
            'reserve_for_remaining': (2, 14, 5),
        }
        for key, _, policy in POLICIES:
            result = evaluate_policy(fixture(), 20, policy)
            self.assertEqual((result['total_reward'],result['total_cost'],result['answered']),expected[key])

    def test_all_rules_respect_budget(self):
        for budget in range(51):
            for _, _, policy in POLICIES:
                result = evaluate_policy(fixture(), budget, policy)
                self.assertLessEqual(result['total_cost'],budget)
                self.assertTrue(all(r['budget_after'] >= 0 for r in result['trajectory']))
                self.assertEqual(len(result['trajectory']),5)
                if policy == reserve_for_remaining and budget >= 5:
                    self.assertEqual(result['answered'],5)

    def test_budget_aware_decision_differs_without_hidden_scores(self):
        # Both models affordable, but B would prevent serving the next 3 requests.
        info={'remaining_budget':10,'remaining_requests':4,'action_mask':[True,True,True]}
        self.assertEqual(expensive_first((0.5,0.8,0.3),info),1)
        self.assertEqual(reserve_for_remaining((0.5,0.8,0.3),info),0)


if __name__ == '__main__':
    unittest.main()
