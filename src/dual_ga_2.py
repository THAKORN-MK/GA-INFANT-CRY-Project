"""LOCO detection followed by label-blind discovery in each rejection pool."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import shutil
import sys
from time import perf_counter
import uuid

import joblib
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from acoustics import NAMES, extract
import discovery
from experiment_loco_2 import CONFIG2, P, inner_roles, preflight
from gpu_svm import GpuOvrSVC, gpu_info
from protocol import AUDIO, C, CONFIG, ROOT, SOURCE, digest, role, save_json, write_csv
import search_loco_2_1 as ga1

SETTINGS = ROOT / 'configs' / 'dual_ga_2.json'
D = json.loads(SETTINGS.read_text(encoding='utf8'))


def partitions(rows, hidden):
    roles = np.array([role(r, hidden) for r in rows])
    train, cal = roles == 'search_train', roles == 'known_calibration'
    evaluate = np.isin(roles, ['known_eval', 'unknown_eval'])
    for ids in [train, cal, roles == 'known_eval']:
        if {r['label'] for r, use in zip(rows, ids) if use} != set(C['labels']) - {hidden}:
            raise ValueError('Invalid known class split')
    if not np.all(train.astype(int) + cal + evaluate == 1):
        raise ValueError('Overlapping or missing roles')
    return train, cal, evaluate


def train_known(X, rows, outer, seed):
    """Only fold 1-3 rows of the four known classes are supplied."""
    y = np.array([r['label'] for r in rows])
    if set(y) != set(C['labels']) - {outer} or any(int(r['validation_fold']) not in C['inner_folds'] for r in rows):
        raise ValueError('Unseen class or held-out fold in GA-1')
    scenarios = [(h, f, np.array(inner_roles(rows, outer, h, f)))
                 for h in C['labels'] if h != outer for f in C['inner_folds']]
    fits = 0

    def fit(ids, mask):
        nonlocal fits
        model = GpuOvrSVC(C=C['svm_C'], gamma=C['svm_gamma']).fit(X[ids][:, mask], y[ids])
        fits += len(model.estimators_)
        return model

    def evaluate(mask):
        details = []
        for hidden, fold, roles in scenarios:
            tr, cal, known, unknown = [roles == r for r in ('train', 'calibration', 'known_eval', 'unknown_eval')]
            model = fit(tr, mask)
            held = cal | known | unknown
            scores = model.decision_function(X[held][:, mask])
            levels = ga1.score_scenario(scores[cal[held]].max(1), scores[known[held]],
                                        scores[unknown[held]].max(1), y[known], model.classes_)
            details.append(dict(hidden=hidden, validation_fold=fold, levels=list(levels)))
        return details

    mask, q, trace = ga1.search('ga', np.random.default_rng(seed), X.shape[1],
                                P['unique_mask_budget'], evaluate)
    model = fit(slice(None), mask)
    return model, mask, q, trace, fits


def freeze_pool(folder, X):
    """No truth, paths, classifier scores or label-ordered IDs are given to discovery."""
    summary, trace, ga_labels, base_labels = discovery.discover_both(X)
    if 'indices' in summary:
        summary['features'] = [NAMES[i] for i in summary['indices']]
    save_json(folder/'ga2_search.json', trace)
    save_json(folder/'discovery.json', summary)
    np.savez(folder/'assignments.npz', ga2=ga_labels, baseline=base_labels)
    save_json(folder/'frozen.json', {name: digest(folder/name) for name in
              ['ga2_search.json', 'discovery.json', 'assignments.npz']})
    return summary, {'ga2': ga_labels, 'baseline': base_labels}


def unblind(pool_truth, hidden, total, labels, metrics):
    if total < 1 or len(pool_truth) != len(labels):
        raise ValueError('Invalid discovery denominators')
    target = pool_truth == hidden
    prevalence = float(target.mean()) if len(target) else 0.
    groups = []
    for g in metrics.get('groups', []):
        members = labels == g['cluster']
        size = int(members.sum())
        if not size or size != g['size'] or g['cluster'] < 0:
            raise ValueError('Invalid cluster membership')
        hits = int(target[members].sum())
        purity, recall = hits / size, hits / total
        counts = Counter(pool_truth[members].tolist())
        found = bool(g['stable'] and purity >= D['min_hidden_purity']
                     and purity - prevalence > D['min_purity_gain_exclusive']
                     and recall >= D['min_discovery_recall'])
        groups.append(dict(**g, hidden_n=hits, hidden_purity=purity, discovery_recall=recall,
                           majority_purity=max(counts.values())/size, composition=dict(counts),
                           qualifies=found))
    recovered = sum(g['hidden_n'] for g in groups if g['qualifies'])
    return dict(groups=groups, discovered=bool(recovered), recovered=recovered,
                discovery_recall=recovered/total, stable=sum(g['stable'] for g in groups),
                hidden_clustered=sum(g['hidden_n'] for g in groups),
                noise=int((labels == -1).sum()) if metrics else None)


def run_round(folder, rows, X, outer, index):
    folder.mkdir()
    train, cal, ev = partitions(rows, outer)
    ids = np.random.default_rng(D['shuffle_seed'] + index).permutation(np.flatnonzero(ev))
    training_rows = [r for r, use in zip(rows, train) if use]
    print(f'GA-1 | hidden {outer} | {len(training_rows)} training clips', flush=True)
    model, mask, q, history, fits = train_known(X[train], training_rows, outer, P['seed'] + index)
    if set(model.classes_) != set(C['labels']) - {outer}:
        raise ValueError('GA-1 must contain exactly four known classes')
    cal_scores = model.decision_function(X[cal][:, mask]).max(axis=1)
    threshold = float(np.quantile(cal_scores, q, method='linear'))
    scores = model.decision_function(X[ids][:, mask])
    if not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError('Non-finite SVM scores')
    mx = scores.max(1)
    rejected = mx < threshold
    pred = np.where(rejected, 'Unknown', model.classes_[scores.argmax(1)])
    joblib.dump(model, folder/'scaler_svm.joblib')
    save_json(folder/'ga1_search.json', history)
    save_json(folder/'model.json', dict(features=list(np.array(NAMES)[mask]), classes=model.classes_.tolist(),
              threshold=threshold, quantile=q, binary_fits=fits,
              train=[r['record_id'] for r in training_rows], calibration=[rows[i]['record_id'] for i in np.flatnonzero(cal)]))
    print(f'GA-2 | {int(rejected.sum())} rejected clips', flush=True)
    summary, assignments = freeze_pool(folder, X[ids[rejected]])
    # Access evaluation truth only after the unlabeled assignments have been frozen.
    truth = np.array([rows[i]['label'] for i in ids])
    unk = truth == outer
    total = int(unk.sum())
    result = dict(hidden=outer, hidden_n=total, known_n=int((~unk).sum()),
                  dimensions=int(mask.sum()), quantile=q, pool=int(rejected.sum()),
                  true_unknown=int((unk & rejected).sum()), false_unknown=int((~unk & rejected).sum()),
                  unknown_recall=float(rejected[unk].mean()),
                  unknown_precision=float(unk[rejected].mean()) if rejected.any() else None,
                  known_frr=float(rejected[~unk].mean()),
                  known_macro_f1=float(f1_score(truth[~unk], pred[~unk], labels=model.classes_,
                                                average='macro', zero_division=0)),
                  auroc=float(roc_auc_score(unk, -mx)), status=summary['status'], binary_fits=fits)
    reports = {}
    predictions = [dict(record_id=rows[i]['record_id'], true_label=truth[j], prediction=pred[j],
                        max_score=float(mx[j]), ga2='', baseline='') for j, i in enumerate(ids)]
    for method, labels in assignments.items():
        metrics = summary.get(method, {})
        report = unblind(truth[rejected], outer, total, labels, metrics)
        reports[method] = report
        result[method+'_clusters'] = len(report['groups'])
        result.update({method+'_'+k: v for k, v in report.items() if k != 'groups'})
        for pos, group in zip(np.flatnonzero(rejected), labels):
            predictions[pos][method] = int(group) if metrics else 'unassigned'
    write_csv(folder/'predictions.csv', predictions)
    save_json(folder/'evaluation.json', reports)
    save_json(folder/'metrics.json', result)
    print(f"Finished {outer} | stable={result['ga2_stable']} | discovered={result['ga2_discovered']}", flush=True)
    return result


def execute(rows):
    gpu = gpu_info()
    from cuml.cluster import HDBSCAN
    gpu['clustering'] = HDBSCAN.__module__ + '.' + HDBSCAN.__name__
    started = perf_counter()
    out = ROOT/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_dual2_') + uuid.uuid4().hex[:10])
    print(out, gpu, flush=True)
    snap = out/'snapshot'
    snap.mkdir(parents=True)
    for p in [*(ROOT/'src').glob('*.py'), *ROOT.glob('requirements*.txt'), CONFIG, CONFIG2,
              ga1.CONFIG21, discovery.SETTINGS, SETTINGS, SOURCE, ROOT/'manifests'/C['version']/'assignments.csv',
              ROOT/'reports'/'METHODS_DUAL_GA_2.md', ROOT/'.vscode'/'tasks.json']:
        shutil.copyfile(p, snap/p.name)
    save_json(out/'environment.json', dict(gpu=gpu, command=sys.argv, executable=sys.executable,
              packages={p: version(p) for p in ('numpy','scipy','librosa','scikit-learn','joblib','hdbscan')},
              snapshot={p.name: digest(p) for p in snap.iterdir()}))
    print('Extracting clip-local acoustic features...', flush=True)
    X = np.stack([extract(AUDIO/r['relative_path']) for r in rows])
    results = [run_round(out/h, rows, X, h, i) for i, h in enumerate(C['labels'])]
    write_csv(out/'results.csv', results)
    save_json(out/'complete.json', dict(protocol=D['version'], rounds=len(results),
              binary_fits=sum(t['binary_fits'] for t in results),
              discovered=[r['hidden'] for r in results if r['ga2_discovered']],
              elapsed_seconds=perf_counter()-started, results_sha256=digest(out/'results.csv'),
              hashes={str(p.relative_to(out)): digest(p) for p in out.glob('*/*') if p.is_file()}))
    print('Complete', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print('Checking Dual GA 2.0 data and protocol...', flush=True)
    if digest(ga1.CONFIG21) != D['ga1_settings_sha256'] or digest(discovery.SETTINGS) != D['ga2_settings_sha256']:
        raise ValueError('Base search settings changed')
    ga1.validate(CONFIG2, P['unique_mask_budget'])
    rows = preflight()
    for h in C['labels']:
        partitions(rows, h)
    print('Preflight passed', len(rows), flush=True)
    if args.execute:
        execute(rows)
