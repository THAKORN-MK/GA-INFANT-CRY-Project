"""GA-2 on the rejected pool, without class identities or GA-1 scores."""
import json
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
from scipy.spatial.distance import cdist
from adaptive_discovery import evaluate, mutate, subsets
from open_set_4 import kernel_contrast, P
from protocol import save_json, digest


def representation(pool, reference=None):
    z=StandardScaler().fit_transform(pool).clip(-4,4)
    if reference is None:
        return z,None
    # Contrast descriptors depend on the original pool, like its standardization.
    # No class labels are supplied for the known reference bank.
    blocks=[np.arange(pool.shape[1]),np.arange(392),np.arange(392,pool.shape[1]),
            np.r_[0:40,196:236],np.r_[120:184,316:380],np.r_[40:120,236:316]]
    extra=[]
    for ix in blocks:
        x,ref=pool[:,ix],reference[:,ix]
        extra.append(kernel_contrast(ref,x))
        scale=StandardScaler().fit(ref)
        a,b=scale.transform(x).clip(-4,4),scale.transform(ref).clip(-4,4)
        intra=cdist(a,a)
        np.fill_diagonal(intra,np.inf)
        across=cdist(a,b)
        for k in (3,10):
            dr=np.partition(across,k-1,axis=1)[:,:k].mean(1)
            dp=np.partition(intra,k-1,axis=1)[:,:k].mean(1)
            extra.append(np.log((dr+1.e-6)/(dp+1.e-6)))
    descriptors=StandardScaler().fit_transform(np.stack(extra,axis=1)).clip(-4,4)
    novelty=rankdata(descriptors[:,::3].mean(1)+.25*descriptors.mean(1))/(len(z)+1)
    return np.column_stack([z,descriptors]),novelty


def priority(stats,labels,novelty):
    # Prefer large stable groups. Where reference features exist, reward
    # groups more distinct from the reference than the rest of the pool.
    best=0.
    for g in stats['groups']:
        if g['stable']:
            fraction=g['size']/len(labels)
            gain=0. if novelty is None else float(novelty[labels==g['cluster']].mean()-.5)
            merit=(min(fraction,.78)+.18*(fraction-.78 if fraction>.78 else 0.)
                   +1.6*gain+.22*g['jaccard']+.10*g['dbcv'])
            best=max(best,merit)
    return [int(stats['stable_coverage']>0),best+.22*stats['stable_coverage']+
            .20*stats['stability']+.12*(stats['dbcv'] or 0.)]


def search(z,base_width,novelty,seed,validation):
    rng=np.random.default_rng(44000+seed)
    screen=subsets(len(z),46000+seed,P['screen_draws'])
    history,seen=[],set()
    for j in range(P['ga2_budget']):
        elite=sorted(history,key=lambda r:r['priority'],reverse=True)[:6]
        while True:
            if j>=16 and rng.random()>.25:
                parents=[elite[i]['gene'] for i in rng.choice(len(elite),2,replace=False)]
                gene=mutate(rng,*z.shape,parents=parents,rate=.2)
            else:
                k=int(rng.integers(8,25))
                cols=rng.choice(base_width,k,replace=False)
                if novelty is not None and rng.random()<.75:
                    xtra=rng.choice(np.arange(base_width,z.shape[1]),int(rng.integers(3,16)),replace=False)
                    cols=np.r_[cols[:int(rng.integers(0,k+1))],xtra]
                    if len(cols)<8: cols=rng.choice(np.arange(base_width,z.shape[1]),8,replace=False)
                gene=dict(indices=sorted(map(int,cols)))
            gene.update(min_cluster_size=6,min_samples=3,cluster_selection_method='eom',epsilon_factor=0.)
            if rng.random()<.32:
                gene.update(min_cluster_size=int(rng.integers(4,11)),min_samples=int(rng.integers(2,5)),
                            cluster_selection_method=str(rng.choice(['leaf','eom'])))
            key=json.dumps(gene,sort_keys=True)
            if key not in seen:break
        seen.add(key)
        stats,labels,_=evaluate(z,gene,screen)
        history.append(dict(index=j,gene=gene,priority=priority(stats,labels,novelty),**stats))
    shortlist=sorted(history,key=lambda r:r['priority'],reverse=True)[:P['shortlist']]
    for row in shortlist:
        stats,labels,_=evaluate(z,row['gene'],validation,audit=True)
        row['validation']=dict(priority=priority(stats,labels,novelty),**stats)
    return history,max(shortlist,key=lambda r:r['validation']['priority'])


def freeze(folder,pool,ref):
    if len(pool)<24:
        raise ValueError('Insufficient pool for this protocol')
    z,novelty=representation(pool,ref)
    val=subsets(len(z),47001,P['selection_draws'])
    audit=subsets(len(z),47002,P['audit_draws'])
    choices={}
    for seed in P['seeds']:
        key=f'seed_{seed}'
        history,winner=search(z,pool.shape[1],novelty,seed,val)
        save_json(folder/f'{key}_trace.json',history)
        choices[key]=winner
        print('GA-2',folder.name,key,'complete',flush=True)
    primary=max(choices,key=lambda k:choices[k]['validation']['priority'])
    save_json(folder/'selection.json',dict(primary=primary,indices={k:v['index'] for k,v in choices.items()}))
    metrics,assignments,trials={},{},{}
    for key,row in choices.items():
        stats,labels,draws=evaluate(z,row['gene'],audit,audit=True)
        metrics[key]=dict(**stats,gene=row['gene'])
        assignments[key]=labels
        trials[key]=draws
    save_json(folder/'discovery.json',metrics)
    np.savez_compressed(folder/'labels.npz',**assignments)
    np.savez_compressed(folder/'resampling.npz',indices=audit,validation=val,**trials)
    np.savez_compressed(folder/'coordinates.npz',z=z,novelty=[] if novelty is None else novelty)
    save_json(folder/'frozen.json',{p.name:digest(p) for p in folder.iterdir() if p.is_file()})
