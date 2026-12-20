import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from experiment_loco_2 import C, P, inner_roles, preflight


class TestLoco2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = preflight()

    def test_inner_roles_do_not_touch_outer_or_holdout(self):
        for outer in C['labels']:
            for hidden in C['labels']:
                if hidden == outer:
                    continue
                for fold in C['inner_folds']:
                    roles = inner_roles(self.rows, outer, hidden, fold)
                    for row, role in zip(self.rows, roles):
                        f, label = int(row['validation_fold']), row['label']
                        if label == outer or f not in C['inner_folds']:
                            self.assertEqual(role, 'excluded')
                        if role == 'unknown_eval':
                            self.assertEqual((label, f), (hidden, fold))
                        if role in ('train', 'calibration', 'known_eval'):
                            self.assertNotIn(label, (outer, hidden))
                    used_folds = {role: {int(r['validation_fold']) for r, x in zip(self.rows, roles) if x == role}
                                  for role in ('train', 'calibration', 'known_eval', 'unknown_eval')}
                    self.assertEqual(used_folds['known_eval'], {fold})
                    self.assertEqual(used_folds['unknown_eval'], {fold})
                    self.assertEqual(len(used_folds['train'] | used_folds['calibration'] | used_folds['known_eval']), 3)

    def test_budget_and_weights(self):
        self.assertEqual(P['unique_mask_budget'], 60)
        self.assertAlmostEqual(sum(P['fitness_weights'].values()), 1)

    def test_invalid_scenario(self):
        with self.assertRaises(ValueError):
            inner_roles(self.rows, C['labels'][0], C['labels'][0], 1)


if __name__ == '__main__':
    unittest.main()
