import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from discovery import P, assess, discover, optimize, stability
from dual_ga import C, split, train_fold


class TestDualGA(unittest.TestCase):
    def test_no_cross_fold_or_noncry_leak(self):
        folds = np.tile(np.arange(1, 6), 3)
        known = np.arange(len(folds)) < 10
        for outer in range(1, 6):
            tr, cal, inner = split(folds, known, outer)
            self.assertFalse(np.any(tr & cal))
            np.testing.assert_array_equal(tr | cal, known & (folds != outer))
            self.assertEqual(len(inner), 3)
            for fit, val in inner:
                self.assertFalse(np.any(fit & val))
                np.testing.assert_array_equal(fit | val, tr)

    def test_search_masks(self):
        for sparse in [False, True]:
            with redirect_stdout(io.StringIO()):
                _, trace = optimize(np.random.default_rng(42), 392,
                                    lambda mask: dict(fitness=float(mask.sum())), sparse=sparse)
            self.assertEqual(len({t['mask'] for t in trace}), P['budget'])
            if sparse:
                self.assertTrue(all(t['dimensions'] == P['discovery_features'] for t in trace))

    def test_insufficient_pool(self):
        summary, trace, labels = discover(np.zeros((3, 392)))
        self.assertEqual(summary['status'], 'insufficient_pool')
        self.assertFalse(trace)
        self.assertTrue(np.all(labels == -1))

    @patch('discovery.cluster', side_effect=lambda x: np.full(len(x), -1))
    def test_noise_not_a_match(self, _):
        self.assertEqual(stability(np.ones((30, 2)), np.zeros(30), 5, 42), {0: 0.})

    @unittest.skipUnless(os.getenv('GA_TEST_GPU') == '1', 'CUDA integration')
    def test_full_fold(self):
        from gpu_svm import gpu_info
        gpu_info()
        folds = np.repeat(np.arange(1, 6), 15)
        y = np.tile(C['labels'], 15)
        x = np.random.default_rng(20).normal(size=(len(y), 392))
        with TemporaryDirectory() as folder, patch.dict(P, budget=2):
            outputs = list(train_fold(Path(folder)/'fold', 1, x, y, folds, folds == 1))
            self.assertEqual([m[0] for m in outputs], ['all', 'random', 'ga1', 'kbest'])
            self.assertEqual(outputs[-1][-1], outputs[-2][-1])
            for _, ids, winner, scores, threshold, _ in outputs:
                np.testing.assert_array_equal(ids, folds == 1)
                self.assertEqual(len(winner), 15)
                self.assertTrue(np.isfinite(scores).all() and np.isfinite(threshold))

    @unittest.skipUnless(os.getenv('GA_TEST_GPU') == '1', 'CUDA integration')
    def test_gpu_stability(self):
        from gpu_svm import gpu_info
        gpu_info()
        x = np.random.default_rng(42).normal(size=(80, 12))
        x[:40] += 4
        result, _ = assess(x, audit=True)
        self.assertGreater(result['dbcv'], 0)
        self.assertEqual(sum(g['stable'] for g in result['groups']), 2)
