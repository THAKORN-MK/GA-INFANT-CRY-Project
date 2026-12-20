import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


class TestGpuSvm(unittest.TestCase):
    def test_missing_cupy_is_fatal(self):
        from gpu_svm import gpu_info
        with patch.dict(sys.modules, {'cupy': None}):
            with self.assertRaisesRegex(RuntimeError, 'CPU fallback is disabled'):
                gpu_info()

    @unittest.skipUnless(os.getenv('GA_TEST_GPU') == '1', 'Set GA_TEST_GPU=1 for CUDA tests')
    def test_gpu_scores_and_reload(self):
        import joblib
        import numpy as np
        from gpu_svm import GpuOvrSVC, gpu_info

        self.assertIn('cuml', gpu_info()['backend'])
        for n in (3, 4):
            with self.subTest(classes=n):
                X = np.repeat(np.eye(n, dtype=np.float32), 6, axis=0)
                y = np.repeat(list('dcba')[:n], 6)
                model = GpuOvrSVC(C=1, gamma='scale').fit(X, y)
                scores = model.decision_function(X)
                self.assertEqual(scores.shape, (len(y), n))
                np.testing.assert_array_equal(model.classes_, np.unique(y))
                np.testing.assert_array_equal(model.predict(X), y)
                for svm in model.estimators_:
                    self.assertEqual(svm.support_vectors_.dtype, np.float64)
                buffer = io.BytesIO()
                joblib.dump(model, buffer)
                buffer.seek(0)
                restored = joblib.load(buffer)
                np.testing.assert_allclose(restored.decision_function(X), scores)


if __name__ == '__main__':
    unittest.main()
