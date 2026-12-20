from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import dual_ga_3_phase2 as p


class TestPhase2(unittest.TestCase):
    def test_fixed_and_small_pool_ranges(self):
        rng = np.random.default_rng(82)
        with patch.dict(p.P, focus_probability=1.):
            for n in [63, 90, 295]:
                draws = [p.propose(rng, n, 392, 'joint') for _ in range(100)]
                if n < 100:
                    self.assertTrue(all(4 <= g['min_cluster_size'] <= 8 and
                                        2 <= g['min_samples'] <= 3 for g in draws))
                else:
                    self.assertTrue(any(g['min_cluster_size'] > 8 for g in draws))
                fixed = p.propose(rng, n, 392, 'fixed', draws[:2])
                for k, v in p.FIXED.items():
                    self.assertEqual(fixed[k], v)

    def test_screening_score_never_overrides_validation(self):
        first = dict(score=[2, 1, 1.], validation=dict(score=[0, 0, .5]))
        second = dict(score=[0, 0, 0.], validation=dict(score=[1, 1, .6]))
        self.assertIs(p.choose([first, second, dict(score=[2, 1, 1.])]), second)

    def test_stable_size_priority(self):
        def score(groups):
            return p.priority(dict(groups=[dict(stable=s, size=n) for n,s in groups],
                                   stability=.8, dbcv=.2, silhouette=.2, stable_coverage=.8), 100)
        self.assertGreater(score([(25, True), (15, True)]), score([(90, True)]))
        self.assertGreater(score([(15, True)]), score([(14, True), (50, False)]))
        self.assertEqual(score([(85, False)])[0], 0)

    def test_draws_are_distinct_and_paired(self):
        for n in (63, 92, 66, 90, 295):
            a, b = [p.ad.subsets(n, p.P[k+'_seed'], p.P[k+'_draws']) for k in ['validation','audit']]
            self.assertEqual(len({tuple(x) for x in a+b}), 80)
            self.assertEqual(len(a[0]), int(.8*n))
            np.testing.assert_array_equal(a, p.ad.subsets(n, p.P['validation_seed'], 30))

    @unittest.skipUnless(os.getenv('GA_TEST_GPU') == '1', 'CUDA integration')
    def test_both_gpu_arms_and_reused_mask(self):
        p.gpu_info()
        x = np.random.default_rng(74).normal(0., .1, (90,392))
        x[:45] += 3
        gene = dict(indices=list(range(12)), **p.FIXED)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), patch.dict(
                p.P, seeds=[42,123], screen_draws=2, validation_draws=3, audit_draws=4,
                shortlist=3, budget=6, population=4, elite=2):
            folder = Path(temp)
            p.freeze(folder, x, gene, {f'seed_{i}':dict(gene=gene) for i in p.P['seeds']})
            choice = p.read(folder/'selection.json')
            with np.load(folder/'assignments.npz') as labels:
                for arm in p.P['arms']:
                    key = choice[arm]['winner']
                    np.testing.assert_array_equal(labels[key], labels[arm+'_selected'])
                    trace = p.read(folder/f'{key}_trace.json')
                    self.assertEqual(len({json.dumps(r['gene'], sort_keys=True) for r in trace}), 6)
                    self.assertEqual(sum('validation' in r for r in trace), 3)
                    self.assertEqual(p.choose(trace)['index'], choice[arm]['indices'][key])
            for name, sha in p.read(folder/'frozen.json').items():
                p.verify(folder/name, sha)
