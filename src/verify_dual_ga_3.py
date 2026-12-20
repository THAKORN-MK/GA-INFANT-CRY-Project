"""Read-only consistency check for a completed phase-one run, no GPU refit."""
import argparse
import json
from pathlib import Path

import numpy as np

import adaptive_discovery as ad
from dual_ga_3 import BASE, P, read, table, verify


def check(condition, context):
    if not condition:
        raise ValueError(f'Inconsistent run: {context}')


def validate(folder):
    verify(BASE/'complete.json', P['receipt_sha256'])
    verify(BASE/'environment.json', P['environment_sha256'])
    verify(BASE/'results.csv', read(BASE/'complete.json')['results_sha256'])
    for root in (BASE, folder):
        receipt = read(root/'complete.json')
        for key, sha in receipt['hashes'].items():
            verify(root/key, sha)
        print(root.name, len(receipt['hashes']), 'verified files')
    check(receipt['source'] == BASE.name and receipt['rounds'] == 5, 'source')
    rows = table(folder/'results.csv')
    primary = table(folder/'comparison.csv')
    seeds = [f'seed_{s}' for s in P['seeds']]
    check(primary == [r for r in rows if r['method'] == 'consensus'], 'comparison')
    baseline = table(BASE/'results.csv')
    check(len(rows) == 30 and len(primary) == 5, 'round count')
    check([r['hidden'] for r in primary] == [r['hidden'] for r in baseline], 'round order')
    check(receipt['discovered'] == [r['hidden'] for r in primary if r['discovered'] == 'True'], 'receipt')
    for old in baseline:
        h = old['hidden']
        root = folder/h
        for key, sha in read(root/'frozen.json').items():
            verify(root/key, sha)
        pool = read(root/'pool.json')
        src = [r for r in table(BASE/h/'predictions.csv') if r['prediction'] == 'Unknown']
        members = table(root/'memberships.csv')
        check(pool == [r['record_id'] for r in src] == [r['record_id'] for r in members], h)
        check(all(a['true_label'] == b['true_label'] and a['ga2'] == b['dual2']
                  for a, b in zip(src, members)), h)
        truth = np.array([r['true_label'] == h for r in src])
        total = int(old['hidden_n'])
        n = len(pool)
        check(n == int(old['pool']) and truth.sum() == int(old['true_unknown']), h)
        stats = read(root/'discovery.json')
        reports = read(root/'evaluation.json')
        with np.load(root/'assignments.npz') as arr, np.load(root/'resampling.npz') as audit:
            indices, trials = audit['indices'], audit['labels']
            check(trials.shape == (5, 50, int(n*.8)), h)
            np.testing.assert_array_equal(indices, ad.subsets(n, P['audit_seed'], 50))
            np.testing.assert_array_equal(arr['consensus'], ad.consensus([arr[s] for s in seeds]))
            merged = [ad.consensus(trials[:, j]) for j in range(50)]
            for i, method in enumerate(seeds + ['consensus']):
                data = stats[method]
                if method in seeds:
                    trace = read(root/f'{method}_trace.json')
                    check(len(trace) == len({json.dumps(t['gene'], sort_keys=True) for t in trace})
                          == P['budget_per_seed'], method)
                    check(max(trace, key=ad.rank)['gene'] == data['gene'], method)
                labels = arr[method]
                np.testing.assert_array_equal(labels, [int(r[method]) for r in members])
                draws = trials[i] if method in seeds else merged
                matches = [ad.jaccard(labels[idx], lab) for idx, lab in zip(indices, draws)]
                groups = reports[method]['groups']
                check({g['cluster'] for g in groups} == set(labels) - {-1}, method)
                recovered, stable = 0, 0
                for g in groups:
                    c = g['cluster']
                    mask = labels == c
                    hits, size = int(truth[mask].sum()), int(mask.sum())
                    jac = np.mean([t.get(c, 0.) for t in matches])
                    ok = jac >= .75 and (data['dbcv'] or 0) > 0 and (g['dbcv'] or 0) > 0
                    passes = ok and hits*5 >= size*4 and hits*n > size*truth.sum() and hits*10 >= total
                    check(abs(jac-g['jaccard']) < 1e-12 and ok == g['stable'], (h, method, c))
                    check(hits == g['hidden_n'] and size == g['size'] and passes == g['qualifies'], method)
                    recovered += hits if passes else 0
                    stable += int(ok)
                row, = [r for r in rows if r['hidden'] == h and r['method'] == method]
                check(int(row['recovered']) == recovered == reports[method]['recovered'], method)
                check(float(row['discovery_recall']) == recovered/total, method)
                check(row['discovered'] == str(bool(recovered)), method)
                check(row['v2_recall'] == old['ga2_discovery_recall'], h)
                check(int(row['stable']) == stable and int(row['noise']) == (labels == -1).sum(), method)
        print(h, n, 'pool entries verified, all 6 results consistent')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    validate(parser.parse_args().run)
