"""Label-free, GPU-only HDBSCAN search and co-association consensus."""
import json
import warnings

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score

from discovery import P as ORIGINAL
from protocol import ROOT

SETTINGS = ROOT / 'configs' / 'dual_ga_3.json'
P = json.loads(SETTINGS.read_text(encoding='utf8'))


def subsets(n, seed, repeats):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(n, int(n * ORIGINAL['subsample']), replace=False)) for _ in range(repeats)]


def mutate(rng, n, width, parents=None, rate=.15):
    """Draw or cross feature sets and density parameters. Keep only legal genomes."""
    lo, hi = P['feature_range']
    minimum, maximum = P['cluster_size_range']
    maximum = min(maximum, n // 3)
    if width < hi or maximum < minimum:
        raise ValueError('Pool is too small for the configured search space')
    if parents is None:
        k = int(rng.integers(lo, hi+1))
        cols = rng.choice(width, k, replace=False)
    else:
        a, b = parents
        union = np.union1d(a['indices'], b['indices'])
        k = int(rng.choice([len(a['indices']), len(b['indices'])]))
        k = int(np.clip(k + rng.integers(-6, 7), lo, hi))
        cols = rng.choice(union, min(k, len(union)), replace=False)
        replace = max(1, int(round(len(cols) * rate)))
        keep = rng.choice(cols, len(cols) - replace, replace=False)
        add = rng.choice(np.setdiff1d(np.arange(width), cols), k-len(keep), replace=False)
        cols = np.concatenate([keep, add])
    gene = dict(indices=sorted(map(int, cols)), min_cluster_size=int(rng.integers(minimum, maximum+1)),
                min_samples=int(rng.integers(P['samples_range'][0], P['samples_range'][1]+1)),
                cluster_selection_method=str(rng.choice(['eom', 'leaf'])),
                epsilon_factor=float(rng.choice(P['epsilon_factors'])))
    if parents is not None:
        for key in sorted(gene.keys() - {'indices'}):
            if rng.random() >= rate:
                gene[key] = parents[int(rng.integers(2))][key]
    return gene


def prepare(Z, gene):
    X = np.ascontiguousarray(Z[:, gene['indices']], dtype=np.float32)
    k = gene['min_samples'] - 1
    scale = np.median(np.partition(squareform(pdist(X)), k, axis=1)[:, k])
    params = {name: gene[name] for name in ('min_cluster_size', 'min_samples', 'cluster_selection_method')}
    params['cluster_selection_epsilon'] = float(scale * gene['epsilon_factor'])
    return X, params


def fit(X, params):
    from cuml.cluster import HDBSCAN
    return HDBSCAN(**params, output_type='numpy').fit_predict(X)


def jaccard(reference, trial):
    """Best match per reference group. Two noise points are not a matching pair."""
    result = {}
    for label in np.unique(reference[reference >= 0]):
        members = reference == label
        result[int(label)] = max((float(np.sum(members & (trial == c)) / np.sum(members | (trial == c)))
                                 for c in np.unique(trial[trial >= 0])), default=0.)
    return result


def consensus(partitions):
    n = len(partitions[0])
    together = np.zeros((n, n), dtype=float)
    for labels in partitions:
        together += (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0)
    distances = 1 - together / len(partitions)
    np.fill_diagonal(distances, 0.)
    tree = linkage(squareform(distances), method='average')
    raw = fcluster(tree, 1-P['agreement'] + 1e-12, criterion='distance')
    labels = np.full(n, -1, dtype=np.int32)
    valid = np.flatnonzero(np.bincount(raw) >= P['cluster_size_range'][0])
    for i, group in enumerate(valid):
        labels[raw == group] = i
    return labels


def quality(X, labels):
    from hdbscan.validity import validity_index
    valid = labels >= 0
    if len(np.unique(labels[valid])) < 2:
        return None, {}, None, 'insufficient_clusters'
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            value, parts = validity_index(X.astype(np.float64), labels, per_cluster_scores=True)
            silhouette = silhouette_score(X[valid], labels[valid])
        if not np.isfinite([value, *parts, silhouette]).all():
            return None, {}, None, 'nonfinite'
    except (ValueError, FloatingPointError, ZeroDivisionError, AssertionError) as exc:
        return None, {}, None, type(exc).__name__
    return float(value), dict(enumerate(map(float, parts))), float(silhouette), None


def measure(X, labels, trials, width):
    dbcv, parts, sil, error = quality(X, labels)
    groups = []
    for c in np.unique(labels[labels >= 0]):
        stability = float(np.mean([t.get(c, 0.) for t in trials])) if trials else 0.
        stable = bool(dbcv is not None and dbcv > 0 and parts[c] > 0 and stability >= ORIGINAL['min_stability'])
        groups.append(dict(cluster=int(c), size=int((labels == c).sum()), jaccard=stability,
                           dbcv=parts.get(c), stable=stable))
    stable_n = sum(g['size'] for g in groups if g['stable'])
    stability = float(np.mean([g['jaccard'] for g in groups])) if groups else 0.
    fitness = -2.
    if dbcv is not None:
        factors = dict(stability=stability, density=(dbcv+1)/2, stable_coverage=stable_n/len(labels),
                       separation=(sil+1)/2, reduction=1-X.shape[1]/width)
        fitness = sum(P['weights'][k]*v for k, v in factors.items())
    return dict(fitness=fitness, dbcv=dbcv, silhouette=sil, error=error, stability=stability,
                stable_coverage=stable_n/len(labels), noise_rate=float((labels == -1).mean()),
                groups=groups, repeats=len(trials))


def evaluate(Z, gene, samples, *, audit=False):
    X, params = prepare(Z, gene)
    labels = fit(X, params)
    trials, subsets_labels = [], []
    # One or zero clusters cannot qualify for the two-cluster DBCV objective.
    if audit or len(np.unique(labels[labels >= 0])) >= 2:
        for idx in samples:
            sub = fit(X[idx], params)
            trials.append(jaccard(labels[idx], sub))
            if audit:
                subsets_labels.append(sub)
    metrics = measure(X, labels, trials, Z.shape[1])
    metrics['epsilon'] = params['cluster_selection_epsilon']
    return metrics, labels, subsets_labels


def rank(record):
    return (record['stable_coverage'] > 0, record['fitness'], -len(record['gene']['indices']))


def search(Z, seed, budget=None):
    rng = np.random.default_rng(seed)
    samples = subsets(len(Z), seed+10000, P['search_repeats'])
    budget = budget or P['budget_per_seed']
    size = P['population']
    seen, history, population = set(), [], []
    stalled, generation = 0, 0
    while len(history) < budget:
        elite = sorted(population, key=rank, reverse=True)[:size//4]
        rate = min(.45, .12 + .08 * stalled)
        if elite:
            sets = [set(t['gene']['indices']) for t in elite]
            similarity = np.mean([len(a & b)/len(a | b) for i, a in enumerate(sets) for b in sets[:i]])
            if similarity > .5:
                rate = max(.30, rate)
        population = elite.copy()
        while len(population) < size and len(history) < budget:
            parents = None
            if elite and rng.random() >= P['immigrant_probability']:
                parents = [elite[i]['gene'] for i in rng.choice(len(elite), 2, replace=False)]
            gene = mutate(rng, *Z.shape, parents=parents, rate=rate)
            key = json.dumps(gene, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            stats, _, _ = evaluate(Z, gene, samples)
            record = dict(generation=generation, mutation=rate, random_draw=parents is None, gene=gene, **stats)
            history.append(record)
            population.append(record)
        improved = not elite or rank(max(population, key=rank)) > rank(elite[0])
        stalled = 0 if improved else stalled+1
        generation += 1
    winner = max(history, key=rank)
    return winner['gene'], history


def combine(Z, winners, main, resampled, samples):
    labels = consensus(main)
    trials = [jaccard(labels[idx], consensus([run[j] for run in resampled]))
              for j, idx in enumerate(samples)]
    # Average squared standardized distances over seed-specific feature sets.
    weights = np.zeros(Z.shape[1])
    for gene in winners:
        weights[gene['indices']] += 1/(len(winners)*len(gene['indices']))
    selected = weights > 0
    X = Z[:, selected]*np.sqrt(weights[selected])
    return measure(X, labels, trials, Z.shape[1]), labels
