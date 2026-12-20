"""Dual GA 4.0. Training, blind assignment and post-freeze evaluation."""
import argparse
from datetime import datetime,timezone
from importlib.metadata import version
import shutil
import sys
from time import perf_counter
import uuid

import joblib
import numpy as np
from sklearn.metrics import f1_score,roc_auc_score

from protocol import C, AUDIO, ROOT, SOURCE, digest, save_json, write_csv
from gpu_svm import gpu_info
from dual_ga_2 import partitions, unblind, D, preflight as validate_audio
from dual_ga_3 import read, table, verify, BASE
from cry_features_4 import extract, NAMES
from open_set_4 import P, train, infer
from discovery_4 import freeze

PREV=ROOT/'runs'/P['previous']


def preflight():
    verify(PREV/'complete.json',P['receipt'])
    receipt=read(PREV/'complete.json')
    if receipt['source']!=BASE.name or receipt['rounds']!=5:
        raise ValueError('Expected complete phase 2 run')
    for name,sha in receipt['hashes'].items():
        verify(PREV/name,sha)
    for f in ['src/dual_ga_2.py','src/adaptive_discovery.py','src/acoustics.py',
              'configs/dual_ga.json','configs/dual_ga_2.json','configs/protocol.json']:
        verify(ROOT/f,digest(PREV/'snapshot'/f.split('/')[-1]))
    rows=validate_audio()
    for h in C['labels']:
        partitions(rows,h)
    return rows


def fit_round(out,rows,X,h,i):
    folder=out/h
    folder.mkdir()
    tr,ca,ev=partitions(rows,h)
    ids=np.random.default_rng(D['shuffle_seed']+i).permutation(np.flatnonzero(ev))
    training=[r for use,r in zip(tr,rows) if use]
    print('Training',h,len(training),flush=True)
    models,plan=train(X[tr],training,h,49000+i)
    joblib.dump(models,folder/'models.joblib')
    save_json(folder/'search.json',plan)
    save_json(folder/'split.json',dict(train=np.flatnonzero(tr).tolist(),
                calibration=np.flatnonzero(ca).tolist(),evaluation=ids.tolist()))
    scores=infer(models,plan['plans'],X[tr],X[ca],X[ids])
    at10=infer(models,{a:dict(p,q=.1) for a,p in plan['plans'].items()},X[tr],X[ca],X[ids])
    for arm,(s,threshold,pred) in scores.items():
        dest=folder/arm
        dest.mkdir()
        rejected=pred=='Unknown'
        print('Pool',h,arm,rejected.sum(),flush=True)
        save_json(dest/'decision.json',dict(scores=s.tolist(),threshold=threshold,threshold_10=at10[arm][1],prediction=pred.tolist(),
                  pool=[rows[i]['record_id'] for i in ids[rejected]]))
        freeze(dest,X[ids[rejected]],X[tr] if arm=='batch' else None)


def evaluate(out,rows,h,arm):
    dest=out/h/arm
    for f,sha in read(dest/'frozen.json').items():
        verify(dest/f,sha)
    ids=read(dest.parent/'split.json')['evaluation']
    decision=read(dest/'decision.json')
    truth=np.array([rows[i]['label'] for i in ids])
    pred=np.array(decision['prediction'])
    rejected=pred=='Unknown'
    unk=truth==h
    total=int(unk.sum())
    stats=read(dest/'discovery.json')
    choice=read(dest/'selection.json')['primary']
    plan=read(dest.parent/'search.json')['plans'][arm]
    known=~unk
    at10=np.array(decision['scores'])>decision['threshold_10']
    common=dict(hidden=h,method=arm,hidden_n=total,known_n=int(known.sum()),
                q=plan['q'],weight=plan['weight'],pool=int(rejected.sum()),
                recall_at10=float(at10[unk].mean()),frr_at10=float(at10[known].mean()),
                true_unknown=int((unk & rejected).sum()),false_unknown=int((known & rejected).sum()),
                unknown_recall=float(rejected[unk].mean()),unknown_precision=float(unk[rejected].mean()),
                known_frr=float(rejected[known].mean()),known_macro_f1=float(f1_score(truth[known],
                pred[known],labels=sorted(set(C['labels'])-{h}),average='macro',zero_division=0)),
                auroc=float(roc_auc_score(unk,decision['scores'])))
    records=[dict(record_id=rows[i]['record_id'],true_label=rows[i]['label'],prediction=pred[j],
             novelty=decision['scores'][j],cluster='',passes=False) for j,i in enumerate(ids)]
    reports,results={},[]
    with np.load(dest/'labels.npz') as labels:
        for k,metric in stats.items():
            r=unblind(truth[rejected],h,total,labels[k],metric)
            reports[k]=r
            passed={g['cluster'] for g in r['groups'] if g['qualifies']}
            members=int(np.isin(labels[k],list(passed)).sum())
            results.append(dict(**common,seed=k,selected=k==choice,stable=r['stable'],noise=r['noise'],
                discovered=r['discovered'],recovered=r['recovered'],discovery_recall=r['discovery_recall'],
                members=members,purity=r['recovered']/members if members else None))
            if k==choice:
                for j,g in zip(np.flatnonzero(rejected),labels[k]):
                    records[j].update(cluster=int(g),passes=int(g) in passed)
    save_json(dest/'evaluation.json',reports)
    write_csv(dest/'predictions.csv',records)
    return results


def execute(rows):
    gpu=gpu_info()
    from cuml.cluster import HDBSCAN
    gpu['clustering']=HDBSCAN.__module__+'.'+HDBSCAN.__name__
    start=perf_counter()
    out=ROOT/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_dual4_')+uuid.uuid4().hex[:10])
    print('Run',out,gpu,flush=True)
    snap=out/'snapshot'
    snap.mkdir(parents=True)
    for f in [*(ROOT/'src').glob('*.py'),*(ROOT/'configs').glob('*.json'),SOURCE,
              ROOT/'reports'/'METHODS_DUAL_GA_4.md',ROOT/'.vscode'/'tasks.json']:
        shutil.copyfile(f,snap/f.name)
    save_json(out/'environment.json',dict(gpu=gpu,executable=sys.executable,command=sys.argv,
        packages={k:version(k) for k in ['numpy','scipy','scikit-learn','librosa','joblib','hdbscan']},
        snapshot={f.name:digest(f) for f in snap.iterdir()}))
    print('Extracting acoustic features',len(NAMES),flush=True)
    X=np.stack([extract(AUDIO/r['relative_path']) for r in rows])
    np.save(out/'features.npy',X)
    save_json(out/'names.json',NAMES)
    for i,h in enumerate(C['labels']):
        fit_round(out,rows,X,h,i)
    results=[r for h in C['labels'] for a in P['arms'] for r in evaluate(out,rows,h,a)]
    main=[r for r in results if r['selected']]
    write_csv(out/'seeds.csv',results)
    write_csv(out/'results.csv',main)
    summary={}
    for arm in P['arms']:
        rr=[r for r in main if r['method']==arm]
        m=sum(r['members'] for r in rr)
        t=sum(r['recovered'] for r in rr)
        s={k:float(np.mean([r[k] for r in rr])) for k in
           ['unknown_recall','discovery_recall','known_frr','known_macro_f1','unknown_precision','auroc']}
        s.update(members=m,recovered=t,purity=t/m if m else None,
                 discovered=[r['hidden'] for r in rr if r['discovered']])
        s['met']={k:s[k] is not None and s[k]>=v for k,v in P['targets'].items()}
        summary[arm]=s
    save_json(out/'complete.json',dict(protocol=P['version'],previous=PREV.name,
       elapsed_seconds=perf_counter()-start,summary=summary,
       hashes={str(f.relative_to(out)):digest(f) for f in out.rglob('*') if f.is_file()}))
    print('Complete',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    data=preflight()
    print('Verified development',len(data),flush=True)
    if args.execute:
        execute(data)
