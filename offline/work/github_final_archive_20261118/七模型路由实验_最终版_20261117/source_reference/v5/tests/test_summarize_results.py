"""Synthetic accounting fixtures only. These are NOT experimental results."""
from copy import deepcopy
from pathlib import Path
import csv
import hashlib
import json
import math
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import summarize_results as sr


def synthetic_complete(ctx):
    rows = []
    for method, seed, episode_id in sorted(sr.expected_matrix(ctx), key=repr):
        cfg = ctx['config']
        action = int(method[6:]) if method.startswith('fixed_') else 0
        answered = min(cfg['episode_length'], int(cfg['budget'] // cfg['costs'][action]))
        spent = answered * cfg['costs'][action]
        reward = min(answered, 10 + 10 * seed if method == 'dqn' else 20)
        row = {key: None for key in ctx['fields']}
        row.update({key: ctx[key] for key in ['config_sha256', 'protocol_sha256', 'manifest_sha256']})
        row.update(method=method, training_seed=seed if method == 'dqn' else None,
                   policy_seed=seed if method in sr.RANDOM_METHODS else None,
                   checkpoint_sha256=hashlib.sha256(str(seed).encode()).hexdigest() if method == 'dqn' else None,
                   episode_id=episode_id, request_count=cfg['episode_length'], total_reward=reward,
                   reward_per_request=reward / cfg['episode_length'], spent_cost=spent,
                   remaining_budget=cfg['budget'] - spent, answered_count=answered,
                   coverage=answered / cfg['episode_length'], score_per_answered=reward / answered,
                   skip_count=cfg['episode_length'] - answered)
        row.update({f'action_{i}_count': answered if i == action else 0 for i in range(7)})
        rows.append(row)
    return rows


class ResultAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = sr.load_context(ROOT)
        cls.fixture = synthetic_complete(cls.base)

    def setUp(self):
        self.ctx = deepcopy(self.base)
        self.rows = deepcopy(self.fixture)
        self.ctx['agreements']['final_test_A07'] = {
            'confirmed_by_A': True, 'confirmed_by_B': True,
            'config_sha256': self.ctx['config_sha256'],
            'protocol_manifest_sha256': self.ctx['protocol_sha256'],
            'mixture_weights_sha256': 'a' * 64, 'confirmed_at': 'SYNTHETIC-TEST-ONLY',
            'checkpoints': [{'training_seed': seed, 'sha256': hashlib.sha256(str(seed).encode()).hexdigest()}
                            for seed in self.ctx['config']['train_seeds']]}

    def row(self, method='dqn'):
        return next(row for row in self.rows if row['method'] == method)

    def test_expected_matrix_and_400_synthetic_rows(self):
        audit, groups = sr.audit_rows(self.rows, self.ctx)
        self.assertEqual((audit['rows'], audit['missing_count'], len(groups)), (400, 0, 20))
        self.assertEqual(audit['status'], 'complete_test')

    def test_actual_a07_is_pending_and_never_changed(self):
        before = (ROOT / 'agreements.json').read_bytes()
        with self.assertRaisesRegex(ValueError, 'A07'):
            sr.audit_rows(self.rows, self.base)
        self.assertEqual(before, (ROOT / 'agreements.json').read_bytes())

    def test_partial_is_explicit_even_if_matrix_complete(self):
        audit, _ = sr.audit_rows(self.rows, self.base, partial=True)
        self.assertEqual(audit['status'], 'preliminary')
        self.assertTrue(audit['a07_issues'])

    def test_missing_rows_not_imputed(self):
        with self.assertRaisesRegex(ValueError, '1 missing'):
            sr.audit_rows(self.rows[:-1], self.ctx)
        audit, groups = sr.audit_rows(self.rows[:-1], self.ctx, partial=True)
        self.assertEqual(audit['missing_count'], 1)
        self.assertEqual(sum(len(g) for g in groups.values()), 399)

    def test_duplicate_rows_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            sr.audit_rows(self.rows + [deepcopy(self.rows[0])], self.ctx, partial=True)

    def test_wrong_provenance_rejected(self):
        for field in ['config_sha256', 'protocol_sha256', 'manifest_sha256']:
            row = deepcopy(self.row())
            row[field] = '0' * 64
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Provenance'):
                sr.validate_row(row, self.ctx)

    def test_wrong_episode_id_rejected(self):
        self.row()['episode_id'] = 'test_99'
        with self.assertRaisesRegex(ValueError, 'episode ID'):
            sr.audit_rows(self.rows, self.ctx)

    def test_wrong_cost_unit_or_wizard_cost_rejected(self):
        row = self.row('fixed_1')
        self.assertEqual(row['spent_cost'], 150)
        row['spent_cost'], row['remaining_budget'] = 200, 100
        with self.assertRaisesRegex(ValueError, 'Costs'):
            sr.audit_rows(self.rows, self.ctx)

    def test_half_unit_cost_is_exact(self):
        row = self.row()
        row['action_0_count'], row['action_1_count'] = 99, 1
        row['spent_cost'], row['remaining_budget'] = 100.5, 199.5
        sr.validate_row(row, self.ctx)
        row['spent_cost'], row['remaining_budget'] = 100.25, 199.75
        with self.assertRaisesRegex(ValueError, 'half-unit'):
            sr.validate_row(row, self.ctx)

    def test_counts_must_sum_and_be_integer(self):
        for value in [99, True, 100.0, -1]:
            row = deepcopy(self.row())
            row['answered_count'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                sr.validate_row(row, self.ctx)

    def test_reward_and_rates_rejected(self):
        for field, value in [('total_reward', 0.5), ('total_reward', 101),
                             ('total_reward', float('nan')), ('coverage', 0.2),
                             ('reward_per_request', float('inf')), ('score_per_answered', 0.999)]:
            row = deepcopy(self.row())
            row[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                sr.validate_row(row, self.ctx)

    def test_no_answer_has_null_conditional_score(self):
        row = self.row()
        row.update(answered_count=0, skip_count=100, total_reward=0,
                   reward_per_request=0, coverage=0, score_per_answered=None,
                   spent_cost=0, remaining_budget=300)
        row.update({f'action_{i}_count': 0 for i in range(7)})
        sr.validate_row(row, self.ctx)
        row['score_per_answered'] = 0
        with self.assertRaisesRegex(ValueError, 'null'):
            sr.validate_row(row, self.ctx)

    def test_fixed_model_cannot_fallback(self):
        row = self.row('fixed_6')
        row['action_6_count'], row['action_0_count'] = 5, 1
        row['spent_cost'], row['remaining_budget'] = 251, 49
        with self.assertRaisesRegex(ValueError, 'Fixed-model'):
            sr.validate_row(row, self.ctx)

    def test_reserve_cannot_skip_under_frozen_budget(self):
        row = self.row('reserve_random')
        row.update(action_0_count=99, answered_count=99, skip_count=1,
                   coverage=.99, score_per_answered=20 / 99, spent_cost=99, remaining_budget=201)
        with self.assertRaisesRegex(ValueError, 'Reserve policies'):
            sr.validate_row(row, self.ctx)

    def test_uniform_cannot_skip_while_affordable(self):
        row = self.row('uniform_affordable')
        row.update(action_0_count=99, answered_count=99, skip_count=1,
                   coverage=.99, score_per_answered=20 / 99, spent_cost=99, remaining_budget=201)
        with self.assertRaisesRegex(ValueError, 'skipped despite'):
            sr.validate_row(row, self.ctx)

    def test_baseline_and_dqn_seed_roles(self):
        for method, field, value in [('dqn', 'training_seed', 9), ('dqn', 'policy_seed', 1),
                                     ('fixed_0', 'training_seed', 0), ('fixed_0', 'policy_seed', 1),
                                     ('uniform_affordable', 'policy_seed', None)]:
            row = deepcopy(self.row(method))
            row[field] = value
            with self.subTest(method=method, field=field), self.assertRaises(ValueError):
                sr.validate_row(row, self.ctx)
        row = self.row('fixed_0')
        row['policy_seed'] = 0
        sr.validate_row(row, self.ctx)

    def test_conflicting_checkpoints_rejected(self):
        self.row()['checkpoint_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'Multiple checkpoints'):
            sr.audit_rows(self.rows, self.ctx)

    def test_a07_checkpoint_mismatch(self):
        self.ctx['agreements']['final_test_A07']['checkpoints'][0]['sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'differ from A07'):
            sr.audit_rows(self.rows, self.ctx)

    def test_validation_does_not_require_final_test_signoff(self):
        ctx = sr.load_context(ROOT, 'val')
        audit, _ = sr.audit_rows(synthetic_complete(ctx), ctx)
        self.assertEqual(audit['status'], 'complete_val')

    def test_seed_means_std_and_deterministic_single_run(self):
        _, groups = sr.audit_rows(self.rows, self.ctx)
        result = sr.summarize(groups, self.ctx['config'])
        self.assertEqual(len(result['per_method']), 12)
        dqn = next(r for r in result['per_method'] if r['method'] == 'dqn')
        self.assertEqual((dqn['runs'], dqn['episodes'], dqn['seed_role']), (3, 60, 'training_seed'))
        self.assertAlmostEqual(dqn['mean_reward_per_request'], .2)
        self.assertAlmostEqual(dqn['std_across_run_means'], .1)
        fixed = next(r for r in result['per_method'] if r['method'] == 'fixed_0')
        self.assertEqual(fixed['runs'], 1)
        self.assertIsNone(fixed['std_across_run_means'])

    def test_conditional_score_is_pooled_not_episode_average(self):
        first, second = deepcopy(self.row()), deepcopy(self.row())
        first.update(total_reward=10, answered_count=10)
        second.update(total_reward=0, answered_count=90)
        summary = sr.summarize({('dqn', 0): [first, second]}, self.ctx['config'])
        self.assertAlmostEqual(summary['per_method'][0]['pooled_score_per_answered'], .1)

    def test_csv_roundtrip_and_nulls(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.csv'
            with path.open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=self.ctx['fields'])
                writer.writeheader()
                writer.writerows(self.rows)
            parsed = sr.read_csv(path, self.ctx['fields'])
            audit, _ = sr.audit_rows(parsed, self.ctx)
            self.assertEqual(audit['rows'], 400)

    def test_csv_duplicate_header_and_decimal_integer_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.csv'
            path.write_text(','.join(self.ctx['fields'] + ['method']) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'headers'):
                sr.read_csv(path, self.ctx['fields'])
            row = deepcopy(self.row())
            row['request_count'] = '100.0'
            with path.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=self.ctx['fields'])
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, 'integer'):
                sr.read_csv(path, self.ctx['fields'])

    def test_report_labels_and_no_overwrite(self):
        audit, groups = sr.audit_rows(self.rows[:1], self.base, partial=True)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'synthetic_report'
            sr.write_report(target, audit, sr.summarize(groups, self.ctx['config']))
            page = (target / 'comparison.html').read_text(encoding='utf-8')
            self.assertIn('不可作为最终结论', page)
            self.assertIn('缺失结果不补零', page)
            self.assertEqual(json.loads((target / 'audit.json').read_text(encoding='utf-8'))['missing_count'], 399)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                sr.write_report(target, audit, {})

    def test_check_only_needs_no_csv_or_evaluator(self):
        self.assertEqual(sr.main(['--check-only']), 0)


if __name__ == '__main__':
    unittest.main()
