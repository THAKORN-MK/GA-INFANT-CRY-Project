"""Two equally budgeted GA-2 searches with separate screening, selection and audit."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import shutil
import sys
from time import perf_counter
import uuid

import numpy as np
from sklearn.preprocessing import StandardScaler

import adaptive_discovery as ad
import dual_ga_3 as phase1
from dual_ga_3 import BASE, extract, gpu_info, read, table, verify
from protocol import ROOT, CONFIG, digest, save_json, write_csv

SETTINGS = ROOT/'configs'/'dual_ga_3_phase2.json'
P = read(SETTINGS)
OLD = ROOT/'runs'/P['previous']
FIXED = dict(min_cluster_size=6, min_samples=3, cluster_selection_method='eom', epsilon_factor=0.)


def preflight():
    verify(OLD/'complete.json', P['receipt'])
    receipt = read(OLD/'complete.json')
    if receipt['source'] != BASE.name or receipt['rounds'] != 5:
        raise ValueError('Source mismatch')
    for key, sha in receipt['hashes'].items():
        verify(OLD/key, sha)
    for file in ('adaptive_discovery.py', 'discovery.py', 'dual_ga_3.py', 'dual_ga_2.py',
                 'dual_ga.json', 'dual_ga_2.json', 'dual_ga_3.json'):
        verify(ROOT/('src' if file.endswith('.py') else 'configs')/file, digest(OLD/'snapshot'/file))
    pools, paths = phase1.preflight()
    for h, ids in pools.items():
        if ids != read(OLD/h/'pool.json'):
            raise ValueError(f'Pool changed {h}')
        verify(BASE/h/'discovery.json', read(BASE/'complete.json')['hashes'][h+'/discovery.json'])
    return pools, paths


def propose(rng, n, width, arm, parents=None, rate=.15):
    gene = ad.mutate(rng, n, width, parents, rate)
    if arm == 'fixed':
        gene.update(FIXED)
    elif n < P['small_pool'] and rng.random() < P['focus_probability']:
        gene['min_cluster_size'] = int(rng.integers(4, 9))
        gene['min_samples'] = int(rng.integers(2, 4))
    return gene


def priority(stats, n):
    # Reward repeatable, sizeable clusters. Diminishing returns for a single giant group.
    good = [g for g in stats['groups'] if g['stable']]
    mass = sum(min(.4, g['size']/n) for g in good)
    substantial = sum(g['size'] >= .15*n for g in good)
    value = (.4*stats['stability'] + .3*mass + .15*(stats['dbcv'] or 0.)
             + .1*(stats['silhouette'] or 0.) + .05*stats['stable_coverage'])
    return [min(substantial, 2), int(bool(good)), value]


def search(Z, seed, arm, initial, validation):
    rng = np.random.default_rng(seed+32000)
    draws = ad.subsets(len(Z), seed+42000, P['screen_draws'])
    history, seen, elite = [], set(), []
    stall = 0
    while len(history) < P['budget']:
        generation = list(elite)
        rate = min(.45, .12 + .08*stall)
        while len(generation) < P['population'] and len(history) < P['budget']:
            if len(history) < len(initial):
                gene = initial[len(history)].copy()
                if arm == 'fixed':
                    gene.update(FIXED)
            else:
                parents = None
                if elite and rng.random() >= P['immigrants']:
                    parents = [elite[i]['gene'] for i in rng.choice(len(elite), 2, replace=False)]
                gene = propose(rng, *Z.shape, arm, parents, rate)
            key = json.dumps(gene, sort_keys=True)
            if key in seen:
                # Initial masks can coincide after locking the density parameters.
                if len(history) < len(initial):
                    initial = initial[:len(history)] + initial[len(history)+1:]
                continue
            seen.add(key)
            stats, labels, _ = ad.evaluate(Z, gene, draws)
            row = dict(index=len(history), gene=gene, mutation=rate, score=priority(stats, len(Z)),
                       partition=labels.tolist(), **stats)
            history.append(row)
            generation.append(row)
        top = sorted(generation, key=lambda t:t['score'], reverse=True)[:P['elite']]
        stall = stall+1 if elite and top[0]['score'] <= elite[0]['score'] else 0
        elite = top
    # Prevent permutations of cluster IDs from occupying the whole shortlist.
    used, shortlist = set(), []
    for row in sorted(history, key=lambda t:t['score'], reverse=True):
        a = np.array(row['partition'])
        key = tuple(sorted(tuple(np.flatnonzero(a == c)) for c in set(a) if c >= 0))
        if key in used or len(key) < 2:
            continue
        used.add(key)
        shortlist.append(row)
        if len(shortlist) == P['shortlist']:
            break
    # Fill any remaining validation slots with distinct genomes.
    ids = {t['index'] for t in shortlist}
    shortlist += [t for t in sorted(history, key=lambda t:t['score'], reverse=True)
                  if t['index'] not in ids][:P['shortlist']-len(shortlist)]
    for row in shortlist:
        stats, _, _ = ad.evaluate(Z, row['gene'], validation, audit=True)
        row['validation'] = dict(score=priority(stats, len(Z)), **stats)
    return history


def choose(history):
    return max((t for t in history if 'validation' in t), key=lambda t:t['validation']['score'])


def freeze(folder, X, start, prior):
    Z = StandardScaler().fit_transform(X.astype(np.float64))
    validation = ad.subsets(len(Z), P['validation_seed'], P['validation_draws'])
    audit = ad.subsets(len(Z), P['audit_seed'], P['audit_draws'])
    labels, trials, stats, choices = {}, {}, {}, {}
    for arm in P['arms']:
        candidates = {}
        for seed in P['seeds']:
            name = f'{arm}_seed_{seed}'
            print('Searching', name, flush=True)
            history = search(Z, seed, arm, [start, prior[f'seed_{seed}']['gene']], validation)
            save_json(folder/f'{name}_trace.json', history)
            candidates[name] = choose(history)
        best = max(candidates, key=lambda k:candidates[k]['validation']['score'])
        choices[arm] = dict(winner=best, indices={k:t['index'] for k,t in candidates.items()})
    save_json(folder/'selection.json', choices)
    # The selection above is immutable before seeing any audit scores.
    for arm, plan in choices.items():
        genes, main, repeated = [], [], []
        for key, idx in plan['indices'].items():
            gene = read(folder/f'{key}_trace.json')[idx]['gene']
            metrics, groups, draws = ad.evaluate(Z, gene, audit, audit=True)
            labels[key], trials[key], stats[key] = groups, draws, dict(gene=gene, **metrics)
            genes.append(gene)
            main.append(groups)
            repeated.append(draws)
        stats[arm+'_consensus'], labels[arm+'_consensus'] = ad.combine(Z, genes, main, repeated, audit)
        winner = plan['winner']
        stats[arm+'_selected'], labels[arm+'_selected'] = stats[winner], labels[winner]
    save_json(folder/'discovery.json', stats)
    np.savez_compressed(folder/'assignments.npz', **labels)
    np.savez_compressed(folder/'resampling.npz', validation=np.array(validation),
                        indices=np.array(audit), **trials)
    save_json(folder/'frozen.json', {f.name:digest(f) for f in folder.iterdir() if f.is_file()})


def execute(pools, paths):
    gpu = gpu_info()
    from cuml.cluster import HDBSCAN
    gpu['clustering'] = HDBSCAN.__module__ + '.' + HDBSCAN.__name__
    start = perf_counter()
    out = ROOT/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_dual3p2_')+uuid.uuid4().hex[:10])
    print('Run', out, gpu, flush=True)
    snap = out/'snapshot'
    snap.mkdir(parents=True)
    for p in [*(ROOT/'src').glob('*.py'), *ROOT.glob('requirements*.txt'), CONFIG, SETTINGS,
              phase1.SETTINGS, ROOT/'configs'/'dual_ga.json', ROOT/'configs'/'dual_ga_2.json',
              ROOT/'reports'/'METHODS_DUAL_GA_3_PHASE2.md', ROOT/'.vscode'/'tasks.json']:
        shutil.copyfile(p, snap/p.name)
    save_json(out/'environment.json', dict(gpu=gpu, command=sys.argv, executable=sys.executable,
              source=BASE.name, previous=OLD.name,
              packages={p:version(p) for p in ('numpy','scipy','librosa','scikit-learn','hdbscan')},
              snapshot={p.name:digest(p) for p in snap.iterdir()}))
    features = {key:extract(path) for key,path in paths.items()}
    for h, ids in pools.items():
        print('Pool', h, len(ids), flush=True)
        folder = out/h
        folder.mkdir()
        save_json(folder/'pool.json', ids)
        old = dict(indices=read(BASE/h/'discovery.json')['indices'], **FIXED)
        freeze(folder, np.stack([features[k] for k in ids]), old, read(OLD/h/'discovery.json'))
    prior = {r['hidden']:r for r in table(OLD/'comparison.csv')}
    results = [dict(r, p1_recovered=prior[h]['recovered'], p1_recall=prior[h]['discovery_recall'])
               for h in pools for r in phase1.score(out/h, h)]
    write_csv(out/'results.csv', results)
    main = [r for r in results if r['method'] == P['primary']]
    write_csv(out/'comparison.csv', main)
    save_json(out/'complete.json', dict(protocol=P['version'], source=BASE.name, previous=OLD.name,
              elapsed_seconds=perf_counter()-start, rounds=len(main), primary=P['primary'],
              discovered=[r['hidden'] for r in main if r['discovered']],
              hashes={str(f.relative_to(out)):digest(f) for f in out.rglob('*') if f.is_file()}))
    print('Complete', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    pools, paths = preflight()
    if args.execute:
        execute(pools, paths)
