"""Research batch inference on a local directory of new WAVs, no training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import uuid

import joblib
import numpy as np

from dual_ga import ROOT, NAMES, extract, gpu_info, pool_report, save_json, write_csv, digest


def predict(run, audio, fold, tf_python):
    receipt = json.loads((run/'complete.json').read_text())
    if receipt['protocol'] != 'Dual-GA-1.0':
        raise ValueError('Expected a completed Dual-GA-1.0 run')
    paths = sorted(p.resolve() for p in audio.iterdir() if p.is_file() and p.suffix.lower() == '.wav')
    if not paths:
        raise ValueError('Expected WAV files in input folder')
    ids = [digest(p) for p in paths]
    if len(set(ids)) != len(ids):
        raise ValueError('Remove duplicate WAVs before discovery')
    # TensorFlow runs outside the cuML process with its own CUDA libraries.
    tf_env = os.environ.copy()
    libs = sorted(tf_python.parent.parent.glob('lib/python*/site-packages/nvidia/*/lib'))
    if libs:
        tf_env['LD_LIBRARY_PATH'] = os.pathsep.join([str(p) for p in libs] +
                                                  [tf_env[k] for k in ['LD_LIBRARY_PATH'] if tf_env.get(k)])
    gate = subprocess.run([str(tf_python), '-B', str(ROOT/'src'/'cry_gate.py')], env=tf_env,
                          input=json.dumps(list(map(str, paths))), text=True, stdout=subprocess.PIPE, check=True)
    decisions = json.loads(gate.stdout.strip().splitlines()[-1])
    if len(decisions) != len(paths) or not set(decisions) <= {'baby', 'not_baby'}:
        raise ValueError('Invalid Stage 1 output')
    gpu = gpu_info()
    md = run / f'fold_{fold}' / 'ga1'
    model = joblib.load(md/'scaler_svm.joblib')
    spec = json.loads((md/'model.json').read_text())
    cols = [NAMES.index(name) for name in spec['features']]
    rows, vectors, pool = [], [], []
    for key, path, decision in zip(ids, paths, decisions):
        prediction, score = decision, None
        if decision == 'baby':
            x = extract(path)
            scores = model.decision_function(x[None, cols])[0]
            if not np.isfinite(scores).all():
                raise ValueError('Invalid SVM score')
            score = float(scores.max())
            prediction = str(model.classes_[scores.argmax()])
            if score < spec['threshold']:
                prediction = 'Unknown'
                vectors.append(x)
                pool.append(key)
        rows.append(dict(record_id=key, filename=path.name, stage1=decision,
                         prediction=prediction, max_score=score))
    out = ROOT/'runs'/('batch_'+uuid.uuid4().hex[:12])
    out.mkdir()
    write_csv(out/'predictions.csv', rows)
    summary, _ = pool_report(out, np.asarray(vectors), pool)
    save_json(out/'complete.json', dict(run=run.name, fold=fold, gpu=gpu, files=len(paths),
              pool=len(pool), discovery=summary['status']))
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path, help='Trusted local Dual-GA run directory')
    parser.add_argument('audio', type=Path, help='Directory of new WAV files')
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--tf-python', type=Path, default=Path.home()/'.venvs/audio-ml-gpu/bin/python')
    args = parser.parse_args()
    predict(args.run, args.audio, args.fold, args.tf_python)
