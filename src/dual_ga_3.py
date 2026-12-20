"""Run only GA-2 on the exact five frozen Dual GA 2.0 pools."""
import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import shutil
import sys
from time import perf_counter
import uuid

import numpy as np
from sklearn.preprocessing import StandardScaler

from acoustics import extract, NAMES
from adaptive_discovery import P, SETTINGS, search, evaluate, combine, subsets
from dual_ga_2 import unblind
from gpu_svm import gpu_info
from protocol import AUDIO, C, CONFIG, ROOT, SOURCE, digest, save_json, write_csv

BASE = ROOT/'runs'/P['source']


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Input hash mismatch: {path}')


def preflight():
    verify(BASE/'complete.json', P['receipt_sha256'])
    verify(BASE/'environment.json', P['environment_sha256'])
    receipt = read(BASE/'complete.json')
    if receipt['protocol'] != 'Dual-GA-2.0' or receipt['rounds'] != 5:
        raise ValueError('Expected a complete Dual GA 2.0 run')
    verify(BASE/'results.csv', receipt['results_sha256'])
    snapshot = read(BASE/'environment.json')['snapshot']
    for path in [CONFIG, SOURCE, ROOT/'src'/'acoustics.py', ROOT/'src'/'dual_ga_2.py',
                 ROOT/'configs'/'dual_ga.json', ROOT/'configs'/'dual_ga_2.json']:
        verify(path, snapshot[path.name])
    manifest = {r['record_id']: r for r in table(SOURCE)}
    pools, paths = {}, {}
    for h in C['labels']:
        for name in ['predictions.csv', 'metrics.json', 'model.json']:
            verify(BASE/h/name, receipt['hashes'][f'{h}/{name}'])
        pred = table(BASE/h/'predictions.csv')
        threshold = read(BASE/h/'model.json')['threshold']
        ids = [r['record_id'] for r in pred if r['prediction'] == 'Unknown']
        if (len(ids) != len(set(ids)) or len(ids) != read(BASE/h/'metrics.json')['pool']
                or ids != [r['record_id'] for r in pred if float(r['max_score']) < threshold]):
            raise ValueError(f'Pool membership mismatch {h}')
        pools[h] = ids
        for key in ids:
            if key not in paths:
                r = manifest[key]
                path = (AUDIO/r['relative_path']).resolve()
                if not path.is_relative_to(AUDIO.resolve()):
                    raise ValueError('Expected development audio only')
                verify(path, r['sha256'])
                paths[key] = path
    print('Verified pool sizes', [len(ids) for ids in pools.values()], flush=True)
    return pools, paths


def freeze(folder, X):
    """Search has no access to file names, scores, membership keys or ground truth."""
    Z = StandardScaler().fit_transform(X.astype(np.float64))
    samples = subsets(len(Z), P['audit_seed'], P['audit_repeats'])
    winners, main, resampled = [], [], []
    metrics, labels = {}, {}
    for seed in P['seeds']:
        name = f'seed_{seed}'
        print('Searching', name, flush=True)
        gene, history = search(Z, seed)
        save_json(folder/f'{name}_trace.json', history)
        stats, groups, trials = evaluate(Z, gene, samples, audit=True)
        metrics[name] = dict(**stats, gene=gene, features=[NAMES[i] for i in gene['indices']])
        labels[name] = groups
        winners.append(gene)
        main.append(groups)
        resampled.append(trials)
        print(name, 'complete', len(history), 'candidates', flush=True)
    metrics['consensus'], labels['consensus'] = combine(Z, winners, main, resampled, samples)
    save_json(folder/'discovery.json', metrics)
    np.savez_compressed(folder/'assignments.npz', **labels)
    np.savez_compressed(folder/'resampling.npz', indices=np.array(samples), labels=np.array(resampled))
    save_json(folder/'frozen.json', {f.name: digest(f) for f in folder.iterdir() if f.is_file()})


def score(folder, hidden):
    for name, sha in read(folder/'frozen.json').items():
        verify(folder/name, sha)
    meta = read(BASE/hidden/'metrics.json')
    pred = table(BASE/hidden/'predictions.csv')
    rejected = [r for r in pred if r['prediction'] == 'Unknown']
    if [r['record_id'] for r in rejected] != read(folder/'pool.json'):
        raise ValueError('Different ordering during evaluation')
    truth = np.array([r['true_label'] for r in rejected])
    if (truth == hidden).sum() != meta['true_unknown']:
        raise ValueError('Different hidden-class count')
    metrics = read(folder/'discovery.json')
    reports, results = {}, []
    with np.load(folder/'assignments.npz') as labels:
        memberships = [dict(record_id=r['record_id'], true_label=r['true_label'], dual2=r['ga2'],
                            **{k: int(labels[k][i]) for k in metrics}) for i, r in enumerate(rejected)]
        for key, stats in metrics.items():
            report = unblind(truth, hidden, meta['hidden_n'], labels[key], stats)
            reports[key] = report
            results.append(dict(hidden=hidden, method=key, pool=len(truth), total=meta['hidden_n'],
                                true_unknown=meta['true_unknown'], clusters=len(report['groups']),
                                stable=report['stable'], noise=report['noise'], dbcv=stats['dbcv'],
                                stability=stats['stability'], discovered=report['discovered'],
                                recovered=report['recovered'], discovery_recall=report['discovery_recall'],
                                v2_recovered=meta['ga2_recovered'], v2_recall=meta['ga2_discovery_recall']))
    save_json(folder/'evaluation.json', reports)
    write_csv(folder/'memberships.csv', memberships)
    return results


def execute(pools, paths):
    gpu = gpu_info()
    from cuml.cluster import HDBSCAN
    gpu['clustering'] = HDBSCAN.__module__ + '.' + HDBSCAN.__name__
    start = perf_counter()
    out = ROOT/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_dual3_')+uuid.uuid4().hex[:10])
    print('Run', out, gpu, flush=True)
    snap = out/'snapshot'
    snap.mkdir(parents=True)
    for p in [*(ROOT/'src').glob('*.py'), *ROOT.glob('requirements*.txt'), CONFIG, SETTINGS,
              ROOT/'configs'/'dual_ga.json', ROOT/'configs'/'dual_ga_2.json',
              ROOT/'reports'/'METHODS_DUAL_GA_3.md', ROOT/'.vscode'/'tasks.json']:
        shutil.copyfile(p, snap/p.name)
    save_json(out/'environment.json', dict(gpu=gpu, command=sys.argv, executable=sys.executable,
              source=BASE.name, packages={p: version(p) for p in ('numpy','scipy','librosa','scikit-learn','hdbscan')},
              snapshot={p.name: digest(p) for p in snap.iterdir()}))
    features = {key: extract(path) for key, path in paths.items()}
    for hidden, ids in pools.items():
        print('Pool', hidden, len(ids), flush=True)
        folder = out/hidden
        folder.mkdir()
        save_json(folder/'pool.json', ids)
        freeze(folder, np.stack([features[k] for k in ids]))
    # No post-hoc selection of the seed with the highest labeled recall.
    results = [r for h in pools for r in score(out/h, h)]
    write_csv(out/'results.csv', results)
    main = [r for r in results if r['method'] == 'consensus']
    write_csv(out/'comparison.csv', main)
    save_json(out/'complete.json', dict(protocol=P['version'], source=BASE.name,
              elapsed_seconds=perf_counter()-start, rounds=len(main),
              discovered=[r['hidden'] for r in main if r['discovered']],
              hashes={str(f.relative_to(out)): digest(f) for f in out.rglob('*') if f.is_file()}))
    print('Complete', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print('Checking frozen Dual GA 2.0 rejection pools...', flush=True)
    pools, paths = preflight()
    if args.execute:
        execute(pools, paths)
