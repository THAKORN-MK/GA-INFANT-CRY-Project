"""Exploratory post-development experiment. Fresh GA-2 seeds and locked 10% gate."""
import argparse
from datetime import datetime,timezone
import shutil
import sys
import uuid
from time import perf_counter
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
import joblib

from protocol import C,ROOT,SOURCE,save_json,write_csv,digest
from dual_ga_4 import read,verify,evaluate,gpu_info,infer,P
from experiment_loco_2 import preflight
from discovery_4 import representation
from open_set_4 import kernel_contrast
import adaptive_discovery as ad

CONFIG=ROOT/'configs'/'dual_ga_4_refine.json'
R=read(CONFIG)
ORIGIN=ROOT/'runs'/R['parent']


def view(pool,bank):
    z,prior=representation(pool,bank)
    rng=np.random.default_rng(50801)
    extra=[]
    for _ in range(12):
        ix=rng.choice(pool.shape[1],pool.shape[1]//2,replace=False)
        extra.append(kernel_contrast(bank[:,ix],pool[:,ix]))
    e=StandardScaler().fit_transform(np.stack(extra,axis=1)).clip(-4,4)
    affinity=rankdata(.6*e.mean(1)+.4*z[:,pool.shape[1]::3].mean(1))/(len(pool)+1.)
    return np.column_stack([z,e]),.25*prior+.75*affinity


def rank(stats,labels,u):
    best=-1.
    for g in stats['groups']:
        if not g['stable']: continue
        inside=labels==g['cluster']
        f=inside.mean()
        # Higher mean ranks than the rest of the pool, normalized for group size.
        enrichment=(u[inside].mean()-u[~inside].mean()) if f<1 else 0.
        score=(min(f,.80)-2.5*max(0.,f-.85)+.80*enrichment+
               .20*g['jaccard']+.1*g['dbcv'])
        best=max(best,score)
    return float(best+.08*stats['stability']+.04*(stats['dbcv'] or 0.))


def propose(rng,width,base,elite):
    k=int(rng.integers(3,17))
    if len(elite)>=6 and rng.random()<.72:
        a,b=[elite[i]['gene'] for i in rng.choice(len(elite),2,replace=False)]
        k=int(np.clip(len(a['indices'])+rng.integers(-2,3),3,20))
        choices=np.union1d(a['indices'],b['indices'])
        selected=set(map(int,rng.choice(choices,min(len(choices),k-1),replace=False)))
    else:
        a=None
        selected=set()
    focus=rng.choice([.15,.45,.8,1.])
    while len(selected)<k:
        selected.add(int(rng.integers(base,width) if rng.random()<focus else rng.integers(base)))
    gene=dict(indices=sorted(selected),min_cluster_size=int(rng.choice([4,6,8,10,12])),
              min_samples=int(rng.choice([2,3,3,4,5])),
              cluster_selection_method=str(rng.choice(['eom','eom','leaf'])),epsilon_factor=0.)
    if a is not None and rng.random()<.65:
        for k in ['min_cluster_size','min_samples','cluster_selection_method']:gene[k]=a[k]
    return gene


def search(z,u,base,seed,validation):
    rng=np.random.default_rng(seed)
    draws=ad.subsets(len(z),seed+62000,5)
    hist,seen,elite=[],set(),[]
    while len(hist)<R['budget']:
        if len(hist)>=18 and len(hist)%6==0:
            elite=sorted(hist,key=lambda t:t['score'],reverse=True)[:6]
        gene=propose(rng,z.shape[1],base,elite)
        if str(gene) in seen:continue
        seen.add(str(gene))
        s,a,_=ad.evaluate(z,gene,draws)
        hist.append(dict(index=len(hist),gene=gene,score=rank(s,a,u),**s))
    shortlist=sorted(hist,key=lambda t:t['score'],reverse=True)[:R['shortlist']]
    for row in shortlist:
        s,a,_=ad.evaluate(z,row['gene'],validation,audit=True)
        row['validation']=dict(score=rank(s,a,u),**s)
    return hist,max(shortlist,key=lambda t:t['validation']['score'])


def freeze(d,X,bank):
    z,u=view(X,bank)
    val=ad.subsets(len(z),63001,R['selection_draws'])
    audit=ad.subsets(len(z),63002,R['audit_draws'])
    winners={}
    for seed in R['seeds']:
        key=f'seed_{seed}'
        history,winners[key]=search(z,u,X.shape[1],seed,val)
        save_json(d/f'{key}_trace.json',history)
        print(key,'complete',flush=True)
    choice=max(winners,key=lambda k:winners[k]['validation']['score'])
    save_json(d/'selection.json',dict(primary=choice,indices={k:r['index'] for k,r in winners.items()}))
    metrics,groups,resampled={},{},{}
    for k,r in winners.items():
        s,groups[k],resampled[k]=ad.evaluate(z,r['gene'],audit,audit=True)
        metrics[k]=dict(**s,gene=r['gene'])
    save_json(d/'discovery.json',metrics)
    np.savez_compressed(d/'labels.npz',**groups)
    np.savez_compressed(d/'resampling.npz',indices=audit,validation=val,**resampled)
    np.savez_compressed(d/'coordinates.npz',z=z,novelty=u)
    save_json(d/'frozen.json',{p.name:digest(p) for p in d.iterdir() if p.is_file()})


def execute(rows):
    gpu=gpu_info()
    from cuml.cluster import HDBSCAN
    gpu['clustering']=HDBSCAN.__module__+'.'+HDBSCAN.__name__
    start=perf_counter()
    out=ROOT/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_dual4r_')+uuid.uuid4().hex[:10])
    print('Run',out,gpu,flush=True)
    snap=out/'snapshot'
    snap.mkdir(parents=True)
    for p in [*(ROOT/'src').glob('*.py'),*(ROOT/'configs').glob('*.json'),SOURCE,
              ROOT/'.vscode'/'tasks.json',ROOT/'reports'/'METHODS_DUAL_GA_4_REFINE.md']:
        shutil.copyfile(p,snap/p.name)
    save_json(out/'environment.json',dict(gpu=gpu,command=sys.argv,executable=sys.executable,
              snapshot={p.name:digest(p) for p in snap.iterdir()}))
    X=np.load(ORIGIN/'features.npy')
    for h in C['labels']:
        d=out/h/'refine'
        d.mkdir(parents=True)
        split=read(ORIGIN/h/'split.json')
        models=joblib.load(ORIGIN/h/'models.joblib')
        tr,ca,ev=split['train'],split['calibration'],split['evaluation']
        plan=dict(read(ORIGIN/h/'search.json')['plans']['batch'],q=R['q'])
        score,threshold,pred=infer(models,{'refine':plan},X[tr],X[ca],X[ev])['refine']
        original=read(ORIGIN/h/'batch'/'decision.json')
        np.testing.assert_allclose(score,original['scores'],rtol=1.e-6,atol=1.e-6)
        np.testing.assert_allclose(threshold,original['threshold_10'],rtol=1.e-6,atol=1.e-6)
        pool=np.array(ev)[pred=='Unknown']
        print('Pool',h,len(pool),flush=True)
        save_json(d.parent/'split.json',split)
        save_json(d.parent/'search.json',dict(plans=dict(refine=plan)))
        save_json(d/'decision.json',dict(scores=score.tolist(),threshold=threshold,threshold_10=threshold,
                  prediction=pred.tolist(),pool=[rows[i]['record_id'] for i in pool]))
        freeze(d,X[pool],X[tr])
    all_rows=[r for h in C['labels'] for r in evaluate(out,rows,h,'refine')]
    main=[r for r in all_rows if r['selected']]
    write_csv(out/'seeds.csv',all_rows)
    write_csv(out/'results.csv',main)
    hits=sum(r['recovered'] for r in main)
    count=sum(r['members'] for r in main)
    s={k:float(np.mean([r[k] for r in main])) for k in
       ['unknown_recall','discovery_recall','known_frr','known_macro_f1','unknown_precision','auroc']}
    s.update(recovered=hits,members=count,purity=hits/count if count else None,
             discovered=[r['hidden'] for r in main if r['discovered']])
    s['met']={k:s[k] is not None and s[k]>=v for k,v in P['targets'].items()}
    save_json(out/'complete.json',dict(protocol=R['version'],parent=ORIGIN.name,summary=dict(refine=s),
              elapsed_seconds=perf_counter()-start,
              hashes={str(f.relative_to(out)):digest(f) for f in out.rglob('*') if f.is_file()}))
    print('Complete',out,flush=True)


def check_parent():
    verify(ORIGIN/'complete.json',R['receipt'])
    for f,sha in read(ORIGIN/'complete.json')['hashes'].items():verify(ORIGIN/f,sha)
    for f in ['dual_ga_2.py','dual_ga_4.py','open_set_4.py','discovery_4.py','adaptive_discovery.py']:
        verify(ROOT/'src'/f,digest(ORIGIN/'snapshot'/f))
    return preflight()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    rows=check_parent()
    if args.execute:execute(rows)
