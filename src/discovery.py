"""Label-free GA search. Only the rejected acoustic vectors enter discovery."""
import json
import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler

from protocol import ROOT

SETTINGS = ROOT / 'configs' / 'dual_ga.json'
P = json.loads(SETTINGS.read_text(encoding='utf8'))


def optimize(rng, width, evaluate, *, random_only=False, sparse=False):
    """Same evaluation budget for independent random draws and GA."""
    history, seen = [], set()
    k = P['discovery_features']
    if sparse and not 1 <= k < width:
        raise ValueError('Invalid discovery feature count')

    def draw():
        if not sparse:
            return rng.random(width) < .5
        m = np.zeros(width, bool)
        m[rng.choice(width, k, replace=False)] = True
        return m

    def rank(item):
        return item['fitness'], -item['dimensions']

    for index in range(P['budget']):
        generation = 0 if index < 16 or random_only else 1 + (index - 16) // 11
        if generation and (index - 16) % 11 == 0:
            parents = [np.array(list(t['mask'])) == '1'
                       for t in sorted(history, key=rank, reverse=True)[:5]]
        for _ in range(1000):
            if not generation or (index - 16) % 11 >= 8:
                mask = draw()
            else:
                a, b = rng.choice(len(parents), 2, replace=False)
                if sparse:
                    genes = rng.choice(np.flatnonzero(parents[a] | parents[b]), k, replace=False)
                    mask = np.zeros(width, bool)
                    mask[genes] = True
                    insert = rng.choice(np.flatnonzero(~mask), 1)
                    mask[rng.choice(genes, 1)] = False
                    mask[insert] = True
                else:
                    mask = np.where(rng.random(width) < .5, parents[a], parents[b])
                    mask ^= rng.random(width) < 6 / width
            if mask.any() and mask.tobytes() not in seen:
                break
        else:
            raise RuntimeError('Search exhausted unique masks')
        seen.add(mask.tobytes())
        history.append(dict(mask=''.join(mask.astype(int).astype(str)), dimensions=int(mask.sum()),
                            generation=generation, **evaluate(mask)))
        if (index + 1) % 10 == 0:
            print(f"  {index+1}/{P['budget']} masks", flush=True)
    return np.array(list(max(history, key=rank)['mask'])) == '1', history


def cluster(X):
    from cuml.cluster import HDBSCAN
    return HDBSCAN(min_cluster_size=P['min_cluster_size'], min_samples=P['min_samples'],
                   output_type='numpy').fit_predict(np.ascontiguousarray(X, dtype=np.float32))


def stability(X, labels, repeats, seed):
    """Best Jaccard match on shared rows. Noise is never a matching cluster."""
    rng = np.random.default_rng(seed)
    groups = {int(c): [] for c in np.unique(labels) if c >= 0}
    if not groups:
        return {}
    for _ in range(repeats):
        idx = np.sort(rng.choice(len(X), int(P['subsample'] * len(X)), replace=False))
        sub = cluster(X[idx])
        for c, scores in groups.items():
            members = labels[idx] == c
            scores.append(max((float(np.sum(members & (sub == j)) / np.sum(members | (sub == j)))
                               for j in np.unique(sub) if j >= 0), default=0.))
    return {c: float(np.mean(s)) for c, s in groups.items()}


def assess(X, audit=False):
    from hdbscan.validity import validity_index
    labels = cluster(X)
    count = len(set(labels) - {-1})
    dbcv, per_cluster, error = None, {}, None
    if count >= 2:
        # Undefined DBCV values cannot qualify a partition.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            try:
                # DBCV uses inverse distances raised to the feature count. A single
                # common factor preserves distance ratios and avoids underflow at 392D.
                coords = X.astype(np.float64)
                if X.shape[1] > 64:
                    coords /= np.sqrt(X.shape[1])
                value, scores = validity_index(coords, labels, per_cluster_scores=True)
                if np.isfinite(value) and np.isfinite(scores).all():
                    dbcv = float(value)
                    per_cluster = {i: float(v) for i, v in enumerate(scores)}
                else:
                    error = 'Non-finite DBCV'
            except (ValueError, FloatingPointError, ZeroDivisionError, AssertionError) as exc:
                error = type(exc).__name__ + ': ' + str(exc)
    repeats = P['audit_repeats' if audit else 'search_repeats']
    scores = stability(X, labels, repeats, P['seed'] + (500 if audit else 400))
    noise = float(np.mean(labels == -1))
    mean = float(np.mean(list(scores.values()))) if scores else 0.
    fitness = -2. if dbcv is None else .45 * dbcv + .35 * mean + .2 * (1-noise)
    groups = [dict(cluster=c, size=int(np.sum(labels == c)), jaccard=s, dbcv=per_cluster.get(c),
                   stable=bool(dbcv is not None and dbcv > 0 and per_cluster[c] > 0 and s >= P['min_stability']))
              for c, s in scores.items()]
    return dict(fitness=fitness, dbcv=dbcv, dbcv_error=error, noise_rate=noise,
                stability=mean, groups=groups), labels


def discover_both(X):
    """Retain baseline membership so it can be scored after unblinding."""
    if len(X) < P['min_pool']:
        empty = np.full(len(X), -1)
        return {'status': 'insufficient_pool', 'n': len(X)}, [], empty, empty.copy()
    Z = StandardScaler().fit_transform(X.astype(np.float64))
    baseline, baseline_labels = assess(Z, audit=True)
    mask, trace = optimize(np.random.default_rng(P['seed']+300), Z.shape[1],
                           lambda m: assess(Z[:, m])[0], sparse=True)
    if all(t['dbcv'] is None for t in trace):
        return dict(status='no_valid_partition', n=len(X), baseline=baseline), trace, np.full(len(X), -1), baseline_labels
    metrics, labels = assess(Z[:, mask], audit=True)
    status = 'pending_review' if any(g['stable'] for g in metrics['groups']) else 'no_stable_cluster'
    return dict(status=status, n=len(X), baseline=baseline, ga2=metrics,
                indices=np.flatnonzero(mask).tolist()), trace, labels, baseline_labels


def discover(X):
    return discover_both(X)[:3]
