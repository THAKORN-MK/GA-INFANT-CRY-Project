"""Run the existing binary deployment model in the separate CryInsight TF environment."""
import json
import sys
from pathlib import Path

import numpy as np

from protocol import ROOT, C, digest


def predict(paths):
    sys.path.insert(0, str(ROOT.parent))
    import tensorflow as tf
    from cryinsight.audio.features import PreprocessingConfig, extract_features, load_preprocessed_waveform
    from cryinsight.models.attention import attention_layer_class
    from cryinsight.training.artefacts import apply_normalizer, load_normalizer

    base = ROOT.parent / 'Models_dbl' / 'binary' / 'runs' / C['source_run'] / 'best_model'
    manifest = json.loads((base/'deployment_manifest.json').read_text())
    for file in manifest['files'].values():
        if digest(base / Path(file['path']).name) != file['sha256']:
            raise ValueError('Binary deployment hash mismatch')
    labels = json.loads((base/'labels_binary_dbl.json').read_text())
    stats = load_normalizer(base/'norm_stats_binary_dbl.npy', expected_run_id=C['source_run'],
                            expected_fold='final_refit')
    config = PreprocessingConfig.stage1_binary()
    attention_layer_class(tf)
    model = tf.keras.models.load_model(base/'best_model_binary_dbl.keras', compile=False)
    predictions = []
    for start in range(0, len(paths), 32):
        tensors = []
        for path in paths[start:start+32]:
            y, sr = load_preprocessed_waveform(path, config=config)
            tensors.append(extract_features(y, sample_rate=sr, config=config))
        probs = model(apply_normalizer(np.stack(tensors), stats), training=False).numpy()
        if probs.shape != (len(tensors), len(labels)) or not np.isfinite(probs).all():
            raise ValueError('Invalid Stage 1 scores')
        predictions.extend(labels[i] for i in probs.argmax(1))
    return predictions


if __name__ == '__main__':
    print(json.dumps(predict(json.load(sys.stdin))))
