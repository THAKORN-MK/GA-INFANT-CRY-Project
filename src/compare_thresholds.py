"""Post-hoc comparison of fixed quantiles on the two local, completed LOCO runs."""
import csv
import json
from collections import defaultdict

import joblib
import numpy as np
from sklearn.metrics import f1_score

from acoustics import NAMES, extract
from gpu_svm import gpu_info
from protocol import AUDIO, C, ROOT, audit, digest, role, write_csv

RUNS = ('20261218T220204Z_loco2_7425ad850b', '20261218T221642Z_loco21_1e10a7e643')


def compare():
    print(gpu_info(), flush=True)
    rows = audit()
    X = np.stack([extract(AUDIO / r['relative_path']) for r in rows])
    y = np.array([r['label'] for r in rows])
    output = []
    for run in RUNS:
        root = ROOT / 'runs' / run
        receipt = json.loads((root / 'complete.json').read_text())
        if receipt['results_sha256'] != digest(root / 'results.csv'):
            raise ValueError('Results hash mismatch')
        with (root / 'results.csv').open() as f:
            for result in csv.DictReader(f):
                hidden, method = result['hidden'], result['method']
                d = root / hidden / method
                model = joblib.load(d / 'scaler_svm.joblib')
                columns = [NAMES.index(n) for n in json.loads((d / 'features.json').read_text())]
                roles = np.array([role(r, hidden) for r in rows])
                ev = np.isin(roles, ['known_eval', 'unknown_eval'])
                known = y[ev] != hidden
                cal = model.decision_function(X[roles == 'known_calibration'][:, columns]).max(1)
                scores = model.decision_function(X[ev][:, columns])
                winners = model.classes_[scores.argmax(1)]
                for q in (.05, .075, .10):
                    threshold = float(np.quantile(cal, q, method='linear'))
                    reject = scores.max(1) < threshold
                    pred = np.where(reject, 'Unknown', winners)
                    metrics = dict(unknown_recall=float(reject[~known].mean()),
                                   known_false_rejection=float(reject[known].mean()),
                                   known_macro_f1=float(f1_score(y[ev][known], pred[known],
                                                                labels=model.classes_, average='macro', zero_division=0)))
                    if q == float(result.get('quantile', .05)):
                        for k, v in metrics.items():
                            np.testing.assert_allclose(v, float(result[k]))
                    output.append(dict(protocol=receipt['protocol'], hidden=hidden, method=method,
                                       quantile=q, threshold=threshold, **metrics))
    return output


if __name__ == '__main__':
    data = compare()
    grouped = defaultdict(list)
    for row in data:
        grouped[row['protocol'], row['method'], row['quantile']].append(
            [row[k] for k in ('unknown_recall', 'known_false_rejection', 'known_macro_f1')])
    for key, values in grouped.items():
        print(key, np.round(100 * np.mean(values, axis=0), 4))
    out = ROOT / 'reports' / 'THRESHOLDS_LOCO.csv'
    if not out.exists():
        write_csv(out, data)
