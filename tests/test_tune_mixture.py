"""Selection correctness tests; synthetic evaluator rows are not experiment results."""
from pathlib import Path
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import tune_mixture as tm


class MixtureSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = tm.load_inputs(ROOT)

    def row(self, seed, episode_id, reward=40):
        result = {
            'method': 'static_mixture', 'training_seed': None, 'policy_seed': seed,
            'checkpoint_sha256': None, 'episode_id': episode_id, 'request_count': 100,
            'total_reward': reward, 'reward_per_request': reward / 100,
            'spent_cost': 100, 'remaining_budget': 200, 'answered_count': 100,
            'coverage': 1.0, 'score_per_answered': reward / 100, 'skip_count': 0,
        }
        for field in ['config_sha256', 'protocol_sha256', 'manifest_sha256']:
            result[field] = self.inputs[field]
        result.update({f'action_{i}_count': 100 if i == 0 else 0 for i in range(7)})
        return result

    def rows(self, seed, reward=40):
        return [self.row(seed, ep['episode_id'], reward)
                for ep in self.inputs['manifest']['episodes']]

    def test_frozen_plan_has_4260_evaluations(self):
        cfg = self.inputs['config']
        self.assertEqual(len(self.inputs['candidates']), 71)
        self.assertEqual(len(self.inputs['candidates']) * len(cfg['baseline_seeds'])
                         * cfg['evaluation_episodes'], 4260)
        self.assertEqual(self.inputs['manifest']['split'], 'val')

    def test_check_only_does_not_import_shared_evaluator(self):
        with patch.object(tm.importlib, 'import_module', side_effect=AssertionError('Not needed')):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(tm.main(['--check-only']), 0)
        self.assertIn('CHECK ONLY', output.getvalue())

    def test_no_test_source_opened(self):
        original = Path.read_bytes
        def guarded(path, *args, **kwargs):
            if path.name == 'test.jsonl':
                raise AssertionError('Test labels must never be loaded by the selector.')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'read_bytes', guarded):
            tm.load_inputs(ROOT)

    def test_valid_rows_accepted(self):
        rows = self.rows(0)
        self.assertIs(tm.validate_episode_rows(rows, self.inputs, 0), rows)

    def test_missing_or_duplicate_episode_rejected(self):
        for rows in [self.rows(0)[:-1], self.rows(0)[1:] + self.rows(0)[:1]]:
            # The second expression is valid reordering; replace its final ID explicitly.
            if len(rows) == 20:
                rows[-1]['episode_id'] = rows[0]['episode_id']
            with self.assertRaises(ValueError):
                tm.validate_episode_rows(rows, self.inputs, 0)

    def test_result_must_be_episode_list(self):
        with self.assertRaises(ValueError):
            tm.validate_episode_rows({'summary': 'not rows'}, self.inputs, 0)

    def test_test_episode_id_and_provenance_rejected(self):
        for field, value in [('episode_id', 'test_00'), ('manifest_sha256', 'wrong'),
                             ('config_sha256', 'wrong'), ('protocol_sha256', 'wrong')]:
            rows = self.rows(0)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                tm.validate_episode_rows(rows, self.inputs, 0)

    def test_wrong_method_seed_or_training_metadata_rejected(self):
        for field, value in [('method', 'dqn'), ('policy_seed', 9),
                             ('training_seed', 0), ('checkpoint_sha256', 'fake')]:
            rows = self.rows(0)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                tm.validate_episode_rows(rows, self.inputs, 0)

    def test_cost_counts_and_half_units_checked(self):
        for field, value in [('spent_cost', 100.5), ('remaining_budget', 201),
                             ('action_0_count', 99), ('spent_cost', float('nan'))]:
            rows = self.rows(0)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                tm.validate_episode_rows(rows, self.inputs, 0)
        rows = self.rows(0)
        rows[0].update(action_0_count=0, action_1_count=100,
                       spent_cost=150, remaining_budget=150)
        tm.validate_episode_rows(rows, self.inputs, 0)

    def test_rewards_and_derived_metrics_checked(self):
        for field, value in [('total_reward', 40.5), ('total_reward', 101),
                             ('coverage', 0.5), ('reward_per_request', 0.9),
                             ('score_per_answered', None)]:
            rows = self.rows(0)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                tm.validate_episode_rows(rows, self.inputs, 0)

    def test_missing_seed_does_not_select(self):
        with self.assertRaises(ValueError):
            tm.summarize_candidate(self.inputs['candidates'][0], {0: self.rows(0)}, self.inputs)

    def test_ties_use_cost_then_candidate_id(self):
        candidates = [{'candidate_id': i} for i in range(4)]
        summaries = [
            {'candidate_id': 0, 'total_reward': 9, 'total_cost_ticks': 1},
            {'candidate_id': 1, 'total_reward': 10, 'total_cost_ticks': 9},
            {'candidate_id': 2, 'total_reward': 10, 'total_cost_ticks': 8},
            {'candidate_id': 3, 'total_reward': 10, 'total_cost_ticks': 8},
        ]
        ranked = tm.rank_candidates(summaries, candidates)
        self.assertEqual([row['candidate_id'] for row in ranked], [2, 3, 1, 0])

    def test_incomplete_candidates_rejected(self):
        with self.assertRaises(ValueError):
            tm.rank_candidates([], self.inputs['candidates'])

    def test_end_to_end_with_synthetic_evaluator_in_temp_directory(self):
        # Two candidates only in this test fixture; production must complete all 71.
        inputs = dict(self.inputs, candidates=self.inputs['candidates'][:2])
        calls = []
        def synthetic(records, manifest, config, policy, seed, output_dir, **kwargs):
            self.assertIs(records, inputs['records_by_id'])
            self.assertEqual(manifest['split'], 'val')
            self.assertEqual(kwargs['method_name'], 'static_mixture')
            calls.append((seed, policy.probabilities))
            reward = 40 if policy.probabilities[0] == 1 else 41
            return self.rows(seed, reward)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'synthetic_only'
            with contextlib.redirect_stdout(io.StringIO()):
                result = tm.tune(inputs, target, synthetic)
            self.assertEqual(result['candidate_id'], 1)
            self.assertEqual(result['status'], 'selected_on_validation_only')
            self.assertEqual(len(calls), 6)
            self.assertEqual(result['probabilities'], [0, 1, 0, 0, 0, 0, 0])
            self.assertTrue((target / 'candidate_summary.csv').exists())
            self.assertEqual(len((target / 'validation_episodes_with_candidate.jsonl')
                                 .read_text(encoding='utf-8').splitlines()), 120)

    def test_failed_evaluator_never_produces_frozen_weights(self):
        def fail(*args, **kwargs):
            raise RuntimeError('Synthetic test failure')
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'failed_synthetic_only'
            with self.assertRaises(RuntimeError):
                tm.tune(self.inputs, target, fail)
            self.assertTrue((target / 'FAILED.json').exists())
            self.assertFalse((target / 'mixture_weights.json').exists())

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            sentinel = target / 'keep.txt'
            sentinel.write_text('preserve', encoding='utf-8')
            with self.assertRaises(ValueError):
                tm.tune(self.inputs, target, lambda *a, **kw: [])
            self.assertEqual(sentinel.read_text(encoding='utf-8'), 'preserve')


if __name__ == '__main__':
    unittest.main()
