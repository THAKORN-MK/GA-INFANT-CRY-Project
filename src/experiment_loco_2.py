"""LOCO-2.0: preflight by default; full extraction or training only by explicit flag."""
import argparse
import csv
import json
import platform
import shutil
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

from protocol import AUDIO, C, CONFIG, ROOT, SOURCE, audit, digest, plan, save_json, write_csv

CONFIG2 = ROOT / 'configs' / 'protocol_loco_2.json'
P = json.loads(CONFIG2.read_text(encoding='utf-8'))


def inner_roles(rows, outer_hidden, inner_hidden, validation_fold):
    """Hold outer class out; within folds 1-3, rotate train/calibration/validation."""
    folds = C['inner_folds']
    if outer_hidden == inner_hidden or inner_hidden not in C['labels'] or validation_fold not in folds:
        raise ValueError('Invalid inner scenario')
    calibration_fold = folds[(folds.index(validation_fold) + 1) % len(folds)]
    train_fold = next(f for f in folds if f not in (validation_fold, calibration_fold))
    roles = []
    for r in rows:
        label, fold = r['label'], int(r['validation_fold'])
        if label == outer_hidden or fold not in folds:
            roles.append('excluded')
        elif fold == validation_fold:
            roles.append('unknown_eval' if label == inner_hidden else 'known_eval')
        elif label == inner_hidden:
            roles.append('excluded')
        elif fold == calibration_fold:
            roles.append('calibration')
        elif fold == train_fold:
            roles.append('train')
        else:
            raise ValueError('Invalid fold')
    return roles


def preflight():
    if P['version'] != 'LOCO-2.0' or C['version'] != P['base_protocol_version']:
        raise ValueError('Incorrect protocol version')
    base = ROOT / 'manifests' / C['version']
    if digest(CONFIG) != P['base_config_sha256'] or digest(base / 'assignments.csv') != P['base_assignments_sha256']:
        raise ValueError('Base protocol or assignments changed')
    rows = audit()
    with (base / 'assignments.csv').open(encoding='utf-8', newline='') as f:
        if list(csv.DictReader(f)) != plan(rows):
            raise ValueError('Assignments do not match source manifest')
    weights = P['fitness_weights']
    if set(weights) != {'known_macro_f1', 'unknown_recall', 'known_acceptance'} or any(v < 0 for v in weights.values()) or abs(sum(weights.values()) - 1) > 1e-9:
        raise ValueError('Invalid fitness weights')
    if P['unique_mask_budget'] < P['population'] or P['population'] < 4:
        raise ValueError('Invalid search budget')
    for outer in C['labels']:
        for hidden in C['labels']:
            if hidden == outer:
                continue
            for fold in C['inner_folds']:
                roles = inner_roles(rows, outer, hidden, fold)
                expected = set(C['labels']) - {outer, hidden}
                for role in ('train', 'calibration', 'known_eval'):
                    if {r['label'] for r, x in zip(rows, roles) if x == role} != expected:
                        raise ValueError(f'Missing class in {outer}/{hidden}/{fold}/{role}')
                if not any(x == 'unknown_eval' for x in roles):
                    raise ValueError(f'Missing simulated unknown in {outer}/{hidden}/{fold}')
    return rows


def check_features(rows):
    import numpy as np
    from acoustics import extract, NAMES
    errors = []
    for i, row in enumerate(rows, 1):
        try:
            x = extract(AUDIO / row['relative_path'])
            if x.shape != (len(NAMES),) or not np.isfinite(x).all():
                raise ValueError('Invalid feature vector')
        except Exception as exc:
            errors.append((row['record_id'], str(exc)))
        if i % 100 == 0 or i == len(rows):
            print(f'Feature check: {i}/{len(rows)}; errors: {len(errors)}', flush=True)
    if errors:
        for record, error in errors:
            print(f'{record}: {error}', file=sys.stderr)
        raise RuntimeError(f'{len(errors)} clips failed feature extraction')
    print('All features passed; no model was fitted.')


def execute(rows, upgraded=False):
    import numpy as np
    import joblib
    from sklearn.metrics import f1_score, roc_auc_score
    from gpu_svm import GpuOvrSVC, gpu_info
    from acoustics import extract, NAMES
    from protocol import role

    extra = []
    protocol = P['version']
    if upgraded:
        import search_loco_2_1 as tuned
        tuned.validate(CONFIG2, P['unique_mask_budget'])
        protocol = tuned.Q['version']
        extra = [tuned.CONFIG21, ROOT / 'reports' / 'METHODS_LOCO_2_1.md']
    gpu = gpu_info()
    print(f"GPU {gpu['device']}: {gpu['name']} | {gpu['backend']} {gpu['cuml']}", flush=True)
    out = ROOT / 'runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + ('loco21_' if upgraded else 'loco2_') + uuid.uuid4().hex[:10])
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    print('Run:', out, flush=True)
    snap = out / 'snapshot'
    snap.mkdir()
    base = ROOT / 'manifests' / C['version']
    for p in [*extra, *sorted((ROOT / 'src').glob('*.py')), CONFIG, CONFIG2, base / 'assignments.csv', base / 'audit.json', SOURCE, ROOT / 'requirements.txt', ROOT / 'requirements-gpu.txt', ROOT / 'reports' / 'METHODS_LOCO_2.md']:
        shutil.copyfile(p, snap / p.name)
    save_json(out / 'environment.json', dict(python=sys.version, executable=sys.executable, platform=platform.platform(), command=sys.argv, gpu=gpu,
        packages={p: version(p) for p in ('numpy', 'scipy', 'librosa', 'soundfile', 'soxr', 'scikit-learn', 'joblib')},
        snapshot={p.name: digest(p) for p in snap.iterdir()}))
    print('Extracting acoustic features (CPU)...', flush=True)
    features = []
    for i, row in enumerate(rows, 1):
        features.append(extract(AUDIO / row['relative_path']))
        if i % 100 == 0 or i == len(rows):
            print(f'Features: {i}/{len(rows)}', flush=True)
    X = np.stack(features)
    y = np.array([r['label'] for r in rows])

    binary_fits = 0

    def fit(ids, mask):
        nonlocal binary_fits
        model = GpuOvrSVC(C=C['svm_C'], gamma=C['svm_gamma']).fit(X[ids][:, mask], y[ids])
        binary_fits += len(model.estimators_)
        return model

    def fitness(mask, scenarios):
        details = []
        for hidden, fold, roles in scenarios:
            train, cal, known, unknown = (roles == x for x in ('train', 'calibration', 'known_eval', 'unknown_eval'))
            model = fit(train, mask)
            # Score all held-out rows together to limit host/device transfers.
            held_out = cal | known | unknown
            scores = model.decision_function(X[held_out][:, mask])
            if upgraded:
                levels = tuned.score_scenario(scores[cal[held_out]].max(axis=1), scores[known[held_out]],
                                               scores[unknown[held_out]].max(axis=1), y[known], model.classes_)
                details.append(dict(hidden=hidden, validation_fold=fold, levels=list(levels)))
                continue
            threshold = float(np.quantile(scores[cal[held_out]].max(axis=1), C['known_score_quantile'], method='linear'))
            s = scores[known[held_out]]
            pred = np.where(s.max(axis=1) < threshold, 'Unknown', model.classes_[s.argmax(axis=1)])
            known_f1 = float(f1_score(y[known], pred, labels=model.classes_, average='macro', zero_division=0))
            acceptance = float((s.max(axis=1) >= threshold).mean())
            recall = float((scores[unknown[held_out]].max(axis=1) < threshold).mean())
            w = P['fitness_weights']
            score = w['known_macro_f1'] * known_f1 + w['unknown_recall'] * recall + w['known_acceptance'] * acceptance
            details.append(dict(hidden=hidden, validation_fold=fold, known_macro_f1=known_f1, unknown_recall=recall, known_acceptance=acceptance, score=score))
        if upgraded:
            return details
        return float(np.mean([d['score'] for d in details])), details

    results = []
    for round_id, hidden in enumerate(C['labels']):
        print('GPU SVM | Outer hidden:', hidden, flush=True)
        d = out / hidden
        d.mkdir()
        scenarios = [(h, f, np.array(inner_roles(rows, hidden, h, f))) for h in C['labels'] if h != hidden for f in C['inner_folds']]
        rng_ga = np.random.default_rng(P['seed'] + round_id)
        rng_random = np.random.default_rng(P['seed'] + 1000 + round_id)
        choices = [('all', np.ones(len(NAMES), dtype=bool), C['known_score_quantile'])]
        if upgraded:
            trace = []
            for name, rng in [('ga', rng_ga), ('random', rng_random)]:
                mask, q, history = tuned.search(name, rng, len(NAMES), P['unique_mask_budget'],
                                                lambda m: fitness(m, scenarios))
                trace.extend(history)
                choices.append((name, mask, q))
        else:
            seen = set()
            trace = []

            def evaluate(mask, method):
                key = mask.tobytes()
                if not mask.any() or key in seen:
                    return None
                seen.add(key)
                score, details = fitness(mask, scenarios)
                trace.append(dict(method=method, mask=''.join(mask.astype(int).astype(str)), dimensions=int(mask.sum()), fitness=score, scenarios=details))
                print(f"  {method}: {len(seen)}/{P['unique_mask_budget']} unique masks", flush=True)
                return (score, -int(mask.sum()), mask.copy())

            # Every evaluated candidate is unique within the method, including across generations.
            population = []
            while len(population) < P['population']:
                item = evaluate(rng_ga.random(len(NAMES)) < .5, 'ga')
                if item is not None:
                    population.append(item)
            while len(seen) < P['unique_mask_budget']:
                population.sort(key=lambda x: x[:2], reverse=True)
                elite = population[:max(2, P['population'] // 3)]
                next_population = elite[:1]
                while len(next_population) < P['population'] and len(seen) < P['unique_mask_budget']:
                    a, b = rng_ga.choice(len(elite), 2, replace=False)
                    child = np.where(rng_ga.random(len(NAMES)) < .5, elite[a][2], elite[b][2])
                    child ^= rng_ga.random(len(NAMES)) < P['mutation_per_gene']
                    item = evaluate(child, 'ga')
                    if item is not None:
                        next_population.append(item)
                population = next_population
            ga_best = max(population, key=lambda x: x[:2])[2]
            seen.clear()
            random_best = None
            while len(seen) < P['unique_mask_budget']:
                item = evaluate(rng_random.random(len(NAMES)) < .5, 'random')
                if item is not None and (random_best is None or item[:2] > random_best[:2]):
                    random_best = item
            choices.extend([('random', random_best[2], C['known_score_quantile']),
                            ('ga', ga_best, C['known_score_quantile'])])
        save_json(d / 'search.json', trace)

        roles = np.array([role(r, hidden) for r in rows])
        train, cal = roles == 'search_train', roles == 'known_calibration'
        ev = (roles == 'known_eval') | (roles == 'unknown_eval')
        for method, mask, quantile in choices:
            md = d / method
            md.mkdir()
            model = fit(train, mask)
            calibration = model.decision_function(X[cal][:, mask]).max(axis=1)
            threshold = float(np.quantile(calibration, quantile, method='linear'))
            s = model.decision_function(X[ev][:, mask])
            mx = s.max(axis=1)
            rejected = mx < threshold
            pred = np.where(rejected, 'Unknown', model.classes_[s.argmax(axis=1)])
            unk = y[ev] == hidden
            result = dict(hidden=hidden, method=method, dimensions=int(mask.sum()), feature_reduction=float(1-mask.mean()), threshold=threshold,
                known_macro_f1=float(f1_score(y[ev][~unk], pred[~unk], labels=model.classes_, average='macro', zero_division=0)),
                unknown_recall=float(rejected[unk].mean()), known_false_rejection=float(rejected[~unk].mean()),
                unknown_auroc=float(roc_auc_score(unk, -mx)), known_n=int((~unk).sum()), unknown_n=int(unk.sum()))
            if upgraded:
                baseline = float(np.quantile(calibration, C['known_score_quantile'], method='linear'))
                rejected05 = mx < baseline
                pred05 = np.where(rejected05, 'Unknown', model.classes_[s.argmax(axis=1)])
                result.update(quantile=quantile, q05_threshold=baseline,
                              q05_unknown_recall=float(rejected05[unk].mean()),
                              q05_known_false_rejection=float(rejected05[~unk].mean()),
                              q05_known_macro_f1=float(f1_score(y[ev][~unk], pred05[~unk], labels=model.classes_,
                                                               average='macro', zero_division=0)))
            results.append(result)
            save_json(md / 'metrics.json', result)
            save_json(md / 'features.json', [n for n, keep in zip(NAMES, mask) if keep])
            write_csv(md / 'per_class.csv', [dict(label=str(label), n=int((y[ev] == label).sum()),
                rejected=int(rejected[y[ev] == label].sum()), rejection_rate=float(rejected[y[ev] == label].mean())) for label in model.classes_])
            write_csv(md / 'predictions.csv', [dict(record_id=rows[i]['record_id'], true_label=y[i], expected='Unknown' if unk[j] else y[i],
                prediction=pred[j], max_score=float(mx[j])) for j, i in enumerate(np.flatnonzero(ev))])
            joblib.dump(model, md / 'scaler_svm.joblib')
    write_csv(out / 'results.csv', results)
    save_json(out / 'complete.json', dict(protocol=protocol, rounds=len(C['labels']), comparisons=len(results),
        gpu_binary_fits=binary_fits, started_utc=start_utc,
        ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=perf_counter()-start, results_sha256=digest(out / 'results.csv')))
    print(f'Complete: {binary_fits} GPU binary SVM fits. Results: {out / "results.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-features', action='store_true')
    mode.add_argument('--execute', action='store_true', help='Train with cuML on NVIDIA GPU (required)')
    parser.add_argument('--protocol', choices=['2.0', '2.1'], default='2.0')
    args = parser.parse_args()
    upgraded = args.protocol == '2.1'
    if upgraded:
        import search_loco_2_1 as tuned
        tuned.validate(CONFIG2, P['unique_mask_budget'])
    print('Checking file hashes and LOCO splits...', flush=True)
    rows = preflight()
    print(f"Preflight passed: LOCO-{args.protocol}, {len(rows)} clips; no model fitted.", flush=True)
    if args.check_features:
        check_features(rows)
    elif args.execute:
        execute(rows, upgraded)


if __name__ == '__main__':
    main()
