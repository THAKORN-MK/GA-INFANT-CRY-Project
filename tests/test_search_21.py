import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from search_loco_2_1 import Q, search, select_level, score_scenario, validate
from experiment_loco_2 import CONFIG2, P


class TestSearch21(unittest.TestCase):
    def test_same_quantile_across_scenarios_and_limit(self):
        scenarios = [dict(levels=[dict(known_acceptance=a, score=s)
                                  for a, s in zip(acceptance, scores)])
                     for acceptance, scores in [([.99, .95, .89], [.65, .55, .95]),
                                                ([.97, .87, .88], [.60, .85, .98])]]
        choice = select_level(scenarios, 200)
        self.assertEqual(choice['quantile'], .075)
        self.assertAlmostEqual(choice['fitness'], .7)
        self.assertAlmostEqual(choice['inner_known_false_rejection'], .09)

    def test_inner_threshold_uses_calibration_only(self):
        known = np.array([[9., 0.], [0., 8.]])
        labels = np.array(['a', 'b'])
        levels = list(score_scenario(np.arange(101), known, np.array([4., 5., 9.]), labels, labels))
        self.assertEqual([s['threshold'] for s in levels], [5., 7.5, 10.])
        self.assertAlmostEqual(levels[0]['unknown_recall'], 1/3)
        self.assertEqual(levels[-1]['known_acceptance'], 0.)

    def test_budget_and_immigration(self):
        validate(CONFIG2, P['unique_mask_budget'])
        def evaluate(mask):
            return [dict(levels=[dict(known_acceptance=.95, score=mask.mean()) for _ in Q['quantiles']])]
        for method in ('ga', 'random'):
            with redirect_stdout(io.StringIO()):
                mask, q, trace = search(method, np.random.default_rng(42), 392, 60, evaluate)
            self.assertEqual(len({t['mask'] for t in trace}), 60)
            self.assertEqual(sum(t['origin'] == 'immigrant' for t in trace), 12 if method == 'ga' else 0)
            self.assertEqual(q, .05)
            self.assertEqual(mask.sum(), max(t['dimensions'] for t in trace))
