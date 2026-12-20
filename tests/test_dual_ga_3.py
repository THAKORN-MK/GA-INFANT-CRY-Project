import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import adaptive_discovery as ad


class TestDual3(unittest.TestCase):
    def test_mutation_is_reproducible_and_bounded(self):
        def stream():
            rng = np.random.default_rng(17)
            parents = [ad.mutate(rng, 63, 392) for _ in range(2)]
            for _ in range(100):
                child = ad.mutate(rng, 63, 392, parents=parents, rate=.45)
                parents = [parents[1], child]
                yield child
        genes = list(stream())
        self.assertEqual(genes, list(stream()))
        for g in genes:
            self.assertEqual(sorted(set(g['indices'])), g['indices'])
            self.assertTrue(8 <= len(g['indices']) <= 64)
            self.assertTrue(4 <= g['min_cluster_size'] <= 21)
            self.assertTrue(2 <= g['min_samples'] <= 12)
            self.assertIn(g['cluster_selection_method'], ['leaf', 'eom'])

    def test_consensus_ignores_noise_and_cluster_numbering(self):
        a = np.repeat([0, 1, -1, 2], [5, 5, 8, 3])
        b = np.repeat([7, 4, -1, 1], [5, 5, 8, 3])
        empty = np.full_like(a, -1)
        c = ad.consensus([a, b, b, empty, empty])
        self.assertEqual(ad.jaccard(c, a), {0: 1., 1: 1.})
        self.assertTrue((c[10:] == -1).all())
        self.assertTrue((ad.consensus([a, b, empty, empty, empty]) == -1).all())

    def test_single_group_fails_even_if_reproducible(self):
        stats = ad.measure(np.ones((10, 8)), np.zeros(10, dtype=int), [{0: 1.}]*50, 392)
        self.assertEqual(stats['error'], 'insufficient_clusters')
        self.assertFalse(stats['groups'][0]['stable'])
        self.assertEqual(stats['stable_coverage'], 0)

    def test_rank_prefers_stable_groups(self):
        def candidate(cov, fitness, k):
            return dict(stable_coverage=cov, fitness=fitness, gene=dict(indices=list(range(k))))
        self.assertGreater(ad.rank(candidate(.1, .4, 15)), ad.rank(candidate(0., .8, 10)))
        self.assertGreater(ad.rank(candidate(.1, .4, 8)), ad.rank(candidate(.1, .4, 10)))

    @unittest.skipUnless(os.getenv('GA_TEST_GPU') == '1', 'CUDA integration')
    def test_gpu_search_and_consensus(self):
        from gpu_svm import gpu_info
        gpu_info()
        x = np.random.default_rng(5).normal(0., .1, size=(120, 392))
        x[:60] += 3.
        samples = ad.subsets(len(x), 44, 4)
        winners, labels, trials = [], [], []
        for seed in [42, 123]:
            gene, trace = ad.search(x, seed, budget=4)
            self.assertEqual(len(set(json.dumps(r['gene']) for r in trace)), 4)
            self.assertEqual(gene, max(trace, key=ad.rank)['gene'])
            stats, lab, sub = ad.evaluate(x, gene, samples, audit=True)
            self.assertEqual(stats['repeats'], 4)
            winners.append(gene)
            labels.append(lab)
            trials.append(sub)
        stats, lab = ad.combine(x, winners, labels, trials, samples)
        self.assertEqual(stats['stable_coverage'], 1.)
        self.assertEqual(ad.jaccard(lab, np.arange(120)//60), {0: 1., 1: 1.})
