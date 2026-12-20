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
import dual_ga_2 as dual


class TestDual2(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(label=h, validation_fold=f, record_id=f'{h}-{f}-{i}')
                     for h in dual.C['labels'] for f in range(1, 6) for i in range(3)]

    def test_outer_hidden_excluded_from_train_and_calibration(self):
        for h in dual.C['labels']:
            tr, cal, ev = dual.partitions(self.rows, h)
            unk = np.array([r['label'] == h for r in self.rows])
            self.assertFalse((unk & (tr | cal)).any())
            self.assertTrue(ev[unk].all())
            self.assertEqual((tr.sum(), cal.sum(), ev.sum()), (36, 12, 27))
            with self.assertRaises(ValueError):
                dual.train_known(None, self.rows, h, 42)

    def test_recovery_excludes_noise_and_unstable_clusters(self):
        truth = np.array(['h']*8 + ['k']*2 + ['h']*7 + ['k']*3 + ['h']*4)
        labels = np.repeat([0, 1, -1], [10, 10, 4])
        groups = [dict(cluster=i, size=10, stable=True) for i in range(2)]
        report = dual.unblind(truth, 'h', 80, labels, dict(groups=groups))
        self.assertTrue(report['discovered'])
        self.assertEqual(report['recovered'], 8)
        self.assertEqual(report['discovery_recall'], .1)
        self.assertFalse(dual.unblind(truth, 'h', 81, labels, dict(groups=groups))['discovered'])
        groups[0]['stable'] = False
        self.assertFalse(dual.unblind(truth, 'h', 80, labels, dict(groups=groups))['discovered'])

    def test_pure_pool_does_not_prove_discovery(self):
        groups = [dict(cluster=0, size=10, stable=True)]
        result = dual.unblind(np.repeat('h', 10), 'h', 20, np.zeros(10), dict(groups=groups))
        self.assertFalse(result['discovered'])
        result = dual.unblind(np.array([]), 'h', 20, np.array([]), {})
        self.assertFalse(result['discovered'])
        self.assertIsNone(result['noise'])

    def test_high_dimensional_dbcv_and_failure_case(self):
        labels = np.repeat([0, 1], 30)
        x = np.random.default_rng(13).normal(size=(60, 392))
        x[:30] += 4
        with patch('discovery.cluster', return_value=labels), patch('discovery.stability', return_value={0: 1., 1: 1.}):
            result, _ = dual.discovery.assess(x)
            self.assertIsNone(result['dbcv_error'])
            self.assertGreater(result['dbcv'], 0.)
            with patch('hdbscan.validity.validity_index', side_effect=AssertionError):
                result, _ = dual.discovery.assess(x)
                self.assertIsNone(result['dbcv'])
                self.assertIn('AssertionError', result['dbcv_error'])
                self.assertFalse(any(g['stable'] for g in result['groups']))

    @unittest.skipUnless(os.getenv('GA_TEST_GPU') == '1', 'CUDA integration')
    def test_round(self):
        dual.gpu_info()
        X = np.random.default_rng(42).normal(size=(len(self.rows), 392)).astype(np.float32)
        with TemporaryDirectory() as tmp, patch.dict(dual.P, unique_mask_budget=16), redirect_stdout(io.StringIO()):
            folder = Path(tmp)/'round'
            result = dual.run_round(folder, self.rows, X, dual.C['labels'][0], 0)
            self.assertEqual(result['binary_fits'], 16*12*3+4)
            self.assertEqual(result['hidden_n'], 15)
            self.assertEqual(result['known_n'], 12)
            self.assertEqual(result['pool'], result['true_unknown']+result['false_unknown'])
            self.assertTrue((folder/'frozen.json').is_file())
