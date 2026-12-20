"""Explicit one-vs-rest cuML fits. Keep string labels and calibration on the host."""
import numpy as np
from sklearn.preprocessing import StandardScaler


def _cupy():
    # Resolve pip's NVRTC inside the venv, including when reloading a saved model.
    from cuda.pathfinder import load_nvidia_dynamic_lib
    load_nvidia_dynamic_lib('nvrtc')
    import cupy
    return cupy


def gpu_info():
    try:
        cp = _cupy()
        import cuml
        from cuml.svm import SVC

        device = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(device.id)
        if cp.arange(4).sum().item() != 6:
            raise RuntimeError('CUDA reduction check failed')
    except Exception as exc:
        raise RuntimeError(
            'CUDA and cuML are required. Use the GA WSL environment with '
            'requirements-gpu.txt and check nvidia-smi. CPU fallback is disabled.'
        ) from exc
    return dict(device=device.id, name=props['name'].decode(),
                cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                backend=f'{SVC.__module__}.{SVC.__name__}',
                cuml=cuml.__version__, cupy=cp.__version__)


class GpuOvrSVC:
    """Train one binary RBF SVM per known class, with positive scores for that class."""

    def __init__(self, C, gamma):
        self.C = C
        self.gamma = gamma

    def fit(self, X, y):
        cp = _cupy()
        from cuml.svm import SVC

        self.scaler = StandardScaler()
        x_gpu = cp.asarray(self.scaler.fit_transform(X), dtype=cp.float64, order='F')
        self.classes_, indices = np.unique(y, return_inverse=True)
        self.estimators_ = []
        for i in range(len(self.classes_)):
            target = cp.asarray(indices == i, dtype=x_gpu.dtype)
            svm = SVC(C=self.C, gamma=self.gamma, kernel='rbf', output_type='cupy')
            svm.fit(x_gpu, target, convert_dtype=False)
            if svm.fit_status_ != 0:
                raise RuntimeError(f'cuML SVM fit failed for {self.classes_[i]}')
            if not isinstance(svm.support_vectors_, cp.ndarray):
                raise RuntimeError('Expected support vectors on the GPU')
            self.estimators_.append(svm)
        return self

    def decision_function(self, X):
        cp = _cupy()

        x_gpu = cp.asarray(self.scaler.transform(X), dtype=cp.float64, order='F')
        scores = cp.column_stack([m.decision_function(x_gpu) for m in self.estimators_])
        return cp.asnumpy(scores)

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]
