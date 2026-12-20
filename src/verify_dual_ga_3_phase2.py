"""Read-only phase 2 checks from saved traces, assignments and resampling labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from dual_ga_3_phase2 import BASE, OLD, P, FIXED, priority, read, table, verify, ad
from verify_dual_ga_3 import check


def replay_choice(folder, n, arm, plan):
    scores = {}
    for seed in P['seeds']:
        key = f'{arm}_seed_{seed}'
        trace = read(folder/f'{key}_trace.json')
        check(len(trace) == len({json.dumps(r['gene'], sort_keys=True) for r in trace}) == P['budget'], key)
        for j,r in enumerate(trace):
            check(r['index'] == j and r['score'] == priority(r,n), key)
            if arm == 'fixed':
                check(all(r['gene'][k] == v for k,v in FIXED.items()), key)
        candidates = [r for r in trace if 'validation' in r]
        check(len(candidates) == P['shortlist'], key)
        for r in candidates:
            v = r['validation']
            check(v['repeats'] == P['validation_draws'] and v['score'] == priority(v,n), key)
        top = max(candidates, key=lambda r:r['validation']['score'])
        check(top['index'] == plan['indices'][key], key)
        check(top['gene'] == read(folder/'discovery.json')[key]['gene'], key)
        scores[key] = top['validation']['score']
    check(max(scores, key=scores.get) == plan['winner'], arm)


def validate(run):
    verify(OLD/'complete.json', P['receipt'])
    verify(BASE/'complete.json', ad.P['receipt_sha256'])
    verify(BASE/'results.csv', read(BASE/'complete.json')['results_sha256'])
    for root in [BASE, OLD, run]:
        receipt = read(root/'complete.json')
        for file,sha in receipt['hashes'].items():
            verify(root/file,sha)
        print(root.name, len(receipt['hashes']), 'hashes OK')
    check(receipt['primary'] == P['primary'] and receipt['rounds'] == 5, 'primary')
    rows = table(run/'results.csv')
    main = table(run/'comparison.csv')
    check(len(rows) == 70 and len(main) == 5 and main == [r for r in rows if r['method']==P['primary']], 'rows')
    check(receipt['discovered'] == [r['hidden'] for r in main if int(r['recovered'])], 'receipt')
    for old in table(OLD/'comparison.csv'):
        h = old['hidden']
        d = run/h
        for file,sha in read(d/'frozen.json').items():
            verify(d/file,sha)
        members = table(d/'memberships.csv')
        pool = read(d/'pool.json')
        pred = [r for r in table(BASE/h/'predictions.csv') if r['prediction']=='Unknown']
        check(pool == read(OLD/h/'pool.json') == [r['record_id'] for r in pred] ==
              [r['record_id'] for r in members], h)
        check(all(r['true_label'] == m['true_label'] and r['ga2']==m['dual2']
                  for r,m in zip(pred,members)), h)
        n, total = len(pool), int(old['total'])
        target = np.array([r['true_label']==h for r in pred])
        choice = read(d/'selection.json')
        stats, reports = read(d/'discovery.json'), read(d/'evaluation.json')
        with np.load(d/'assignments.npz') as labs, np.load(d/'resampling.npz') as draws:
            samples = draws['indices']
            np.testing.assert_array_equal(samples, ad.subsets(n, P['audit_seed'], P['audit_draws']))
            np.testing.assert_array_equal(draws['validation'], ad.subsets(n, P['validation_seed'], P['validation_draws']))
            for arm in P['arms']:
                plan = choice[arm]
                replay_choice(d,n,arm,plan)
                keys = list(plan['indices'])
                selected, consensus = arm+'_selected', arm+'_consensus'
                np.testing.assert_array_equal(labs[selected],labs[plan['winner']])
                np.testing.assert_array_equal(labs[consensus],ad.consensus([labs[k] for k in keys]))
                audit = {k:draws[k] for k in keys}
                audit[selected] = audit[plan['winner']]
                audit[consensus] = [ad.consensus([audit[k][i] for k in keys]) for i in range(len(samples))]
                for k, trials in audit.items():
                    a = labs[k]
                    np.testing.assert_array_equal(a,[int(r[k]) for r in members])
                    check(len(trials)==P['audit_draws'], k)
                    jaccards = [ad.jaccard(a[ix],b) for ix,b in zip(samples,trials)]
                    groups = reports[k]['groups']
                    check(set(a)-{-1} == {g['cluster'] for g in groups},k)
                    recovered = stable_count = 0
                    for g in groups:
                        c = g['cluster']
                        mask = a == c
                        hits, size = int(target[mask].sum()), int(mask.sum())
                        j = np.mean([m.get(c,0.) for m in jaccards])
                        stable = j >= .75 and (stats[k]['dbcv'] or 0)>0 and (g['dbcv'] or 0)>0
                        passed = stable and hits*5>=size*4 and hits*n>size*target.sum() and hits*10>=total
                        check(abs(j-g['jaccard'])<1e-12 and stable==g['stable'] and passed==g['qualifies'],(h,k,c))
                        check(size==g['size'] and hits==g['hidden_n'],k)
                        recovered += hits if passed else 0
                        stable_count += int(stable)
                    r, = [r for r in rows if r['hidden']==h and r['method']==k]
                    check(recovered==int(r['recovered'])==reports[k]['recovered'] and
                          recovered/total==float(r['discovery_recall']), k)
                    check(r['discovered']==str(bool(recovered)) and int(r['stable'])==stable_count,k)
                    check(int(r['noise'])==int((a==-1).sum()) and int(r['true_unknown'])==target.sum(),k)
                    check(r['p1_recall']==old['discovery_recall'] and r['v2_recall']==old['v2_recall'],k)
        print(h, n, 'entries, both selections and all 14 evaluations OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    validate(parser.parse_args().folder)
