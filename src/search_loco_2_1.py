"""LOCO-2.1 selection using only inner calibration and evaluation scores."""
import json

import numpy as np
from sklearn.metrics import f1_score

from protocol import ROOT, digest

CONFIG21 = ROOT / 'configs' / 'protocol_loco_2_1.json'
Q = json.loads(CONFIG21.read_text(encoding='utf8'))


def validate(base_path, budget):
    if digest(base_path) != Q['base_protocol_sha256']:
        raise ValueError('LOCO-2.0 protocol changed')
    if not (2 <= Q['elite'] <= Q['initial_population'] <= budget):
        raise ValueError('Invalid population')
    if not np.isclose(sum(Q['weights'].values()), 1) or min(Q['weights'].values()) < 0:
        raise ValueError('Invalid weights')
    if not Q['quantiles'] or not all(0 < q < 1 for q in Q['quantiles']):
        raise ValueError('Invalid quantiles')


def score_scenario(cal, known, unknown, labels, classes):
    """Inputs are the maximum calibration/unknown scores and the known score matrix."""
    maxima = known.max(axis=1)
    winners = classes[known.argmax(axis=1)]
    for q in Q['quantiles']:
        threshold = float(np.quantile(cal, q, method='linear'))
        prediction = np.where(maxima < threshold, 'Unknown', winners)
        metrics = dict(
            unknown_recall=float((unknown < threshold).mean()),
            known_acceptance=float((maxima >= threshold).mean()),
            known_macro_f1=float(f1_score(labels, prediction, labels=classes,
                                          average='macro', zero_division=0)))
        yield dict(quantile=q, threshold=threshold,
                   score=sum(w * metrics[k] for k, w in Q['weights'].items()), **metrics)


def ranking(item):
    excess = max(0.0, item['inner_known_false_rejection'] - Q['max_inner_known_false_rejection'])
    return -excess, item['fitness'], -item['dimensions'], -item['quantile']


def select_level(scenarios, dimensions):
    # The same quantile must be applied in every scenario for this candidate.
    levels = []
    for i, q in enumerate(Q['quantiles']):
        measurements = [s['levels'][i] for s in scenarios]
        levels.append(dict(quantile=q, dimensions=dimensions,
                           inner_known_false_rejection=float(np.mean([1-m['known_acceptance'] for m in measurements])),
                           fitness=float(np.mean([m['score'] for m in measurements]))))
    return max(levels, key=ranking)


def search(method, rng, n_features, budget, evaluate):
    if method not in ('random', 'ga'):
        raise ValueError(method)
    trace, seen = [], set()

    def draw():
        return rng.random(n_features) < .5

    def add(mask, generation, origin):
        if not mask.any() or mask.tobytes() in seen:
            return False
        seen.add(mask.tobytes())
        scenarios = evaluate(mask)
        choice = select_level(scenarios, int(mask.sum()))
        trace.append(dict(method=method, mask=''.join(mask.astype(int).astype(str)),
                          generation=generation, origin=origin, scenarios=scenarios, **choice))
        print(f'  {method}: {len(trace)}/{budget} unique masks', flush=True)
        return True

    while len(trace) < (budget if method == 'random' else Q['initial_population']):
        add(draw(), 0, 'random')
    generation = 0
    while len(trace) < budget:
        generation += 1
        parents = sorted(trace, key=ranking, reverse=True)[:Q['elite']]
        masks = np.array([list(p['mask']) for p in parents]) == '1'
        accepted = 0
        while accepted < Q['children'] and len(trace) < budget:
            a, b = rng.choice(len(parents), 2, replace=False)
            child = np.where(rng.random(n_features) < .5, masks[a], masks[b])
            child ^= rng.random(n_features) < Q['expected_mutations'] / n_features
            accepted += add(child, generation, 'crossover')
        accepted = 0
        while accepted < Q['immigrants'] and len(trace) < budget:
            accepted += add(draw(), generation, 'immigrant')
    best = max(trace, key=ranking)
    return np.array(list(best['mask'])) == '1', best['quantile'], trace
