"""Five known classes with an out-of-fold baby gate and exploratory discovery."""
import argparse
import csv
import shutil
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import f1_score

from acoustics import NAMES, extract
from discovery import SETTINGS, P, discover, optimize
from gpu_svm import GpuOvrSVC, gpu_info
from protocol import AUDIO, ROOT, C, SOURCE, CONFIG, audit, digest, save_json, write_csv

BINARY = ROOT.parent / 'Models_dbl' / 'binary' / 'runs' / C['source_run']
ASSIGN = BINARY / 'fold_assignments.csv'
OOF = BINARY / 'oof_predictions.csv'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def gate():
    if digest(ASSIGN) != P['binary_assignments_sha256'] or digest(OOF) != P['binary_oof_sha256']:
        raise ValueError('Unexpected Stage 1 records')
    known = {r['record_id']: r for r in audit()}
    predictions = {r['record_id']: r for r in read_rows(OOF)}
    rows, excluded, groups = [], [], {}
    for r in read_rows(ASSIGN):
        key = r['record_id']
        p = predictions.pop(key)
        fold = int(r['validation_fold'])
        if (p['run_id'] != C['source_run'] or p['sample_kind'] != 'original'
                or p['fold'] != str(fold) or p['label'] != r['label']
                or p['filepath'] != r['filepath'] or p['group_id'] != r['group_id']
                or groups.setdefault(r['group_id'], fold) != fold
                or p['predicted_label'] not in ('baby', 'not_baby')):
            raise ValueError(f'Invalid gate row {key}')
        if r['label'] == 'baby':
            if key not in known:
                excluded.append(key)
                continue
            ref = known.pop(key)
            if any(r[k] != ref[k] for k in ('sha256', 'relative_path')):
                raise ValueError(f'Input mismatch {key}')
            label = ref['label']
        else:
            label = 'not_baby'
            if p['predicted_label'] == 'baby':
                path = (AUDIO / r['relative_path']).resolve()
                if not path.is_relative_to(AUDIO.resolve()) or digest(path) != r['sha256']:
                    raise ValueError(f'Non-cry input mismatch {key}')
        rows.append(dict(record_id=key, relative_path=r['relative_path'], fold=fold, label=label,
                         stage1=p['predicted_label'], source=r['source_dataset']))
    if predictions or known:
        raise ValueError('Incomplete alignment')
    return rows, excluded


def split(folds, known, outer):
    calibration = outer % 5 + 1
    search = known & (folds != outer) & (folds != calibration)
    inner = [(search & (folds != f), search & (folds == f)) for f in sorted(set(folds[search]))]
    if len(inner) != 3:
        raise ValueError('Expected three inner folds')
    return search, known & (folds == calibration), inner


def f1(truth, pred):
    return float(f1_score(truth, pred, labels=C['labels'], average='macro', zero_division=0))


def train_fold(folder, outer, X, y, folds, passed):
    folder.mkdir()
    train, cal, inner = split(folds, y != 'not_baby', outer)
    ev = (folds == outer) & passed
    for ids in [train, cal, *[ids for pair in inner for ids in pair]]:
        if set(y[ids]) != set(C['labels']):
            raise ValueError('Missing known class')

    def fit(ids, mask):
        return GpuOvrSVC(C=C['svm_C'], gamma=C['svm_gamma']).fit(X[ids][:, mask], y[ids])

    def score(mask):
        values = [f1(y[v], fit(t, mask).predict(X[v][:, mask])) for t, v in inner]
        return dict(inner_f1=values, fitness=float(.9*np.mean(values) + .1*(1-mask.mean())))

    width = X.shape[1]
    masks = {'all': np.ones(width, bool)}
    for method, offset in [('random', 1000), ('ga1', 0)]:
        print(f'Fold {outer} | {method}', flush=True)
        masks[method], trace = optimize(np.random.default_rng(P['seed']+outer+offset),
                                        width, score, random_only=method == 'random')
        save_json(folder / f'{method}_search.json', trace)
    masks['kbest'] = SelectKBest(f_classif, k=int(masks['ga1'].sum())).fit(X[train], y[train]).get_support()
    for method, mask in masks.items():
        md = folder / method
        md.mkdir()
        model = fit(train, mask)
        threshold = float(np.quantile(model.decision_function(X[cal][:, mask]).max(1), P['quantile']))
        scores = model.decision_function(X[ev][:, mask])
        winner = model.classes_[scores.argmax(1)]
        mx = scores.max(1)
        if not np.isfinite(mx).all() or not np.isfinite(threshold):
            raise ValueError('Invalid decision scores')
        save_json(md / 'model.json', dict(features=list(np.array(NAMES)[mask]), threshold=threshold,
                                         evaluation=outer, calibration=outer % 5 + 1,
                                         training=sorted(map(int, set(folds[train])))))
        joblib.dump(model, md / 'scaler_svm.joblib')
        yield method, ev, winner, mx, threshold, int(mask.sum())


def pool_report(out, X, ids):
    summary, trace, labels = discover(X)
    if 'indices' in summary:
        summary['features'] = [NAMES[i] for i in summary['indices']]
    save_json(out / 'discovery.json', summary)
    save_json(out / 'ga2_search.json', trace)
    stable = {g['cluster'] for g in summary.get('ga2', {}).get('groups', []) if g['stable']}
    with (out / 'review.csv').open('x', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['record_id', 'cluster', 'status', 'human_review', 'external_validation', 'notes'])
        for key, label in zip(ids, labels):
            status = ('pending_review' if label in stable else 'unstable' if label >= 0
                      else 'noise' if 'ga2' in summary else summary['status'])
            writer.writerow([key, int(label), status, '', '', ''])
    return summary, labels


def execute(rows, excluded):
    gpu = gpu_info()
    start = perf_counter()
    out = ROOT / 'runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_dual_') + uuid.uuid4().hex[:10])
    snap = out / 'snapshot'
    snap.mkdir(parents=True)
    print('Run', out, gpu, flush=True)
    for path in [*sorted((ROOT/'src').glob('*.py')), *sorted(ROOT.glob('requirements*.txt')),
                 CONFIG, SETTINGS, SOURCE, ASSIGN, OOF, ROOT/'reports'/'METHODS_DUAL_GA.md']:
        shutil.copyfile(path, snap / path.name)
    save_json(out / 'environment.json', dict(gpu=gpu, executable=sys.executable, command=sys.argv,
              packages={p: version(p) for p in ['numpy', 'librosa', 'scikit-learn', 'hdbscan', 'joblib']},
              snapshot={p.name: digest(p) for p in snap.iterdir()}, excluded=excluded))
    y = np.array([r['label'] for r in rows])
    folds = np.array([r['fold'] for r in rows])
    passed = np.array([r['stage1'] == 'baby' for r in rows])
    known = y != 'not_baby'
    X = np.full((len(rows), len(NAMES)), np.nan, dtype=np.float32)
    for j, i in enumerate(np.flatnonzero(passed | known), 1):
        X[i] = extract(AUDIO / rows[i]['relative_path'])
        if j % 200 == 0:
            print('Acoustic vectors', j, flush=True)
    methods = ['all', 'random', 'ga1', 'kbest']
    outputs = {m: np.full(len(rows), 'not_baby', dtype='<U32') for m in methods}
    closed = {m: a.copy() for m, a in outputs.items()}
    for outer in range(1, 6):
        for m, ev, winner, mx, threshold, width in train_fold(out/f'fold_{outer}', outer, X, y, folds, passed):
            closed[m][ev] = winner
            outputs[m][ev] = np.where(mx < threshold, 'Unknown', winner)
            for j, i in enumerate(np.flatnonzero(ev)):
                rows[i].update({m+'_score': float(mx[j]), m+'_threshold': threshold, m+'_dimensions': width})
    results = []
    for m, pred in outputs.items():
        if (pred[passed] == 'not_baby').any():
            raise RuntimeError('Missing out-of-fold predictions')
        results.append(dict(method=m, closed_macro_f1=f1(y[known], closed[m][known]),
                            open_macro_f1=f1(y[known], pred[known]),
                            known_rejected=int((pred[known] == 'Unknown').sum()),
                            conditional_frr=float((pred[known & passed] == 'Unknown').mean()),
                            noncry_as_known=int(np.isin(pred[~known], C['labels']).sum()),
                            noncry_as_unknown=int((pred[~known] == 'Unknown').sum())))
        for i, r in enumerate(rows):
            r[m] = pred[i]
            r[m+'_closed'] = closed[m][i]
            for suffix in ('_score', '_threshold', '_dimensions'):
                r.setdefault(m+suffix, '')
    write_csv(out/'results.csv', results)
    write_csv(out/'predictions.csv', rows)
    pool = np.flatnonzero(outputs['ga1'] == 'Unknown')
    print('GA-2 | rejected clips', len(pool), flush=True)
    summary, groups = pool_report(out, X[pool], [rows[i]['record_id'] for i in pool])
    # Only inspect source metadata after the unsupervised search has finished.
    sources = {str(g): dict(Counter(rows[i]['source'] for i in pool[groups == g])) for g in set(groups)}
    save_json(out/'complete.json', dict(protocol=P['version'], records=len(rows), known=int(known.sum()),
              stage1_pass=int(passed.sum()), missed_cry=int((known & ~passed).sum()), pool=len(pool),
              status=summary['status'], source_counts=sources, elapsed_seconds=perf_counter()-start,
              hashes={p.name: digest(p) for p in out.iterdir() if p.is_file()}))
    print('Complete', out, summary['status'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print('Verifying Stage 1 OOF and development audio...', flush=True)
    rows, excluded = gate()
    print('Aligned', len(rows), 'excluded', len(excluded), flush=True)
    if args.execute:
        execute(rows, excluded)
