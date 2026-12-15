import copy
from pathlib import Path
import unittest
from protocol_lib import (load_json,validate_config,validate_approvals,
                          mixture_candidates,episode_manifest,train_means)

ROOT=Path(__file__).resolve().parents[1]

class SupportTests(unittest.TestCase):
    def setUp(self):
        self.cfg=load_json(ROOT/'config_frozen.json')
        self.log=load_json(ROOT/'agreements.json')

    def approved_fixture(self):
        cfg=copy.deepcopy(self.cfg)
        cfg['status']='frozen'
        log=copy.deepcopy(self.log)
        for row in log['initial_decisions']:
            row['confirmed_by_A']=True
            row['confirmed_by_B']=True
            row['confirmed_at']='TEST FIXTURE ONLY'
        return cfg,log

    def test_config_dimensions(self):
        self.assertTrue(validate_config(self.cfg))
        self.cfg['action_dim']=7
        with self.assertRaises(ValueError):validate_config(self.cfg)

    def test_boolean_cost_rejected(self):
        self.cfg['costs'][0]=True
        with self.assertRaises(ValueError):validate_config(self.cfg)

    def test_pending_approval_rejected(self):
        self.cfg['status']='frozen'
        self.log['initial_decisions'][0]['confirmed_by_B']=False
        with self.assertRaises(ValueError):validate_approvals(self.cfg,self.log)

    def test_approved_matching_fixture(self):
        cfg,log=self.approved_fixture()
        self.assertTrue(validate_approvals(cfg,log))

    def test_changed_agreed_value_rejected(self):
        cfg,log=self.approved_fixture()
        cfg['budget']=301
        with self.assertRaises(ValueError):validate_approvals(cfg,log)

    def test_missing_confirmation_time_rejected(self):
        cfg,log=self.approved_fixture()
        log['initial_decisions'][0]['confirmed_at']=None
        with self.assertRaises(ValueError):validate_approvals(cfg,log)

    def test_mixture_count_probability_order(self):
        candidates=mixture_candidates(7)
        self.assertEqual(len(candidates),71)
        self.assertEqual(candidates[7]['probabilities'][:2],[0.25,0.75])
        for i,row in enumerate(candidates):
            self.assertEqual(row['candidate_id'],i)
            self.assertAlmostEqual(sum(row['probabilities']),1)
            self.assertTrue(all(p>=0 for p in row['probabilities']))
        self.assertEqual(len({tuple(r['probabilities']) for r in candidates}),71)

    def test_manifest_reproducible_disjoint(self):
        rows=[{'sample_id':str(i)} for i in range(7)]
        first=episode_manifest(rows,'val',2026,3,2,'example')
        second=episode_manifest(rows,'val',2026,3,2,'example')
        self.assertEqual(first,second)
        flat=[sid for e in first['episodes'] for sid in e['sample_ids']]
        self.assertEqual(len(set(flat)),6)
        self.assertEqual(first['unused_rows'],1)

    def test_manifest_insufficient_rows(self):
        with self.assertRaises(ValueError):episode_manifest([], 'val',0,100,20,'x')

    def test_training_mean(self):
        rows=[{'scores':{'x':1}},{'scores':{'x':0}}]
        self.assertEqual(train_means(rows,['x'])[0]['mean_score'],0.5)


class HalfUnitTests(unittest.TestCase):
    def setUp(self):
        self.cfg=load_json(ROOT/'config_frozen.json')

    def test_frozen_cost_1_5_accepted(self):
        self.assertEqual(self.cfg['costs'],[1,1.5,3,4,4,5,50])
        self.assertTrue(validate_config(self.cfg))

    def test_half_ticks_exact(self):
        from protocol_lib import to_half_ticks
        self.assertEqual([to_half_ticks(c) for c in self.cfg['costs']],[2,3,6,8,8,10,100])
        self.assertEqual(to_half_ticks(self.cfg['budget']),600)

    def test_invalid_numeric_costs_rejected(self):
        for value in [True,0,-1,float('inf'),float('nan'),0.25,1.1]:
            with self.subTest(value=value):
                cfg=copy.deepcopy(self.cfg)
                cfg['costs'][1]=value
                with self.assertRaises(ValueError):validate_config(cfg)

    def test_half_cost_manual_trajectory(self):
        from protocol_lib import to_half_ticks
        remaining=to_half_ticks(6)
        costs=[to_half_ticks(c) for c in self.cfg['costs']]
        balances=[]
        for action in [2,0,1]:
            remaining-=costs[action]
            balances.append(remaining/2)
        self.assertEqual(balances,[3,2,0.5])

    def test_affordability_boundary(self):
        from protocol_lib import to_half_ticks
        cost=to_half_ticks(1.5)
        self.assertTrue(cost<=to_half_ticks(1.5))
        self.assertFalse(cost<=to_half_ticks(1))

    def test_normalized_budget_identical(self):
        for remaining in [300,298.5,1.5,0.5,0]:
            self.assertEqual(remaining/300,(remaining*2)/600)


if __name__=='__main__':unittest.main()
