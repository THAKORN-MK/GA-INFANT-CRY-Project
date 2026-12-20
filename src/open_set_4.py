"""Ensembled GPU SVM and a separate transductive, leave-one-out batch score."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from experiment_loco_2 import inner_roles
from protocol import C, ROOT
from gpu_svm import GpuOvrSVC, _cupy

SETTINGS = ROOT/'configs'/'dual_ga_4.json'
P = json.loads(SETTINGS.read_text(encoding='utf8'))


def kernel_contrast(reference, batch, calibration=None):
    """Fit reference-vs-batch kernel ridge on GPU. No cry class labels.

    Analytic LOO predictions exclude the query's own membership. Each calibration
    point is external. This score depends on the batch and cannot score streams.
    """
    cp = _cupy()
    n, m = len(reference), len(batch)
    if n < 2 or m < 2:
        raise ValueError('Need multiple references and queries')
    pieces = [reference,batch] if calibration is None else [reference,batch,calibration]
    x = StandardScaler().fit(reference).transform(np.concatenate(pieces)).clip(-4,4)
    x = cp.asarray(x,dtype=cp.float64)
    all_sq = (x*x).sum(1)
    d = cp.maximum(all_sq[:,None]+all_sq[:n+m][None,:]-2*x@x[:n+m].T,0.)
    d /= cp.maximum(cp.median(d[:n,:n]),1.e-9)
    k = .55*cp.exp(-d*.45)+.45*cp.exp(-d*2.5)
    inv = cp.linalg.inv(k[:n+m]+.08*cp.eye(n+m))
    target = cp.concatenate([cp.full(n,-m/(n+m)),cp.full(m,n/(n+m))])
    alpha = inv@target
    loo = target[n:]-alpha[n:]/cp.diag(inv)[n:]
    result = cp.asnumpy(cp.concatenate([k[n+m:]@alpha,loo]))
    if not np.isfinite(result).all():
        raise ValueError('Invalid contrast')
    return result


def confidence(scores):
    ordered = np.sort(scores,axis=1)
    return -.85*ordered[:,-1]-.15*(ordered[:,-1]-ordered[:,-2])


def normalize(scores,ncal):
    a = scores[:ncal]
    return (scores-np.median(a))/max(.001,np.std(a))


def simulate(rows,outer):
    if (set(r['label'] for r in rows)!=set(C['labels'])-{outer}
            or any(int(r['validation_fold']) not in C['inner_folds'] for r in rows)):
        raise ValueError('Only training folds of known classes allowed')
    for h in sorted(set(C['labels'])-{outer}):
        for fold in C['inner_folds']:
            role = np.array(inner_roles(rows,outer,h,fold))
            train,cal,ev = [np.flatnonzero(role==k) for k in ('train','calibration','known_eval')]
            # Simulate a cohort enriched with a novel class without training on it.
            unk = np.array([i for i,r in enumerate(rows) if r['label']==h])
            yield train,cal,ev,unk


def rates(scores,cal_n,known_n,q):
    threshold = float(np.quantile(scores[:cal_n],1-q))
    r = scores[cal_n:]>threshold
    return float(r[known_n:].mean()),float(r[:known_n].mean())


def choose_level(grid):
    # Minimize known false rejections once the inner recall target is met.
    return max(grid,key=lambda g:(min(P['inner_recall'],g['recall'])-.30*g['frr'],
                                   g['recall'],-g['q']))


def train(X,rows,outer,seed):
    scenarios = list(simulate(rows,outer))
    y = np.array([r['label'] for r in rows])
    rng = np.random.default_rng(seed)
    history, saved, seen = [],[],set()
    while len(history)<P['ga1_budget']:
        j=len(history)
        if j==0:
            mask=np.ones(X.shape[1],bool)
        elif j==1:
            mask=np.arange(X.shape[1])<392
        elif j<10 or j%5==0:
            mask=rng.random(X.shape[1])<rng.uniform(.35,.88)
        else:
            best=np.argsort([-r['fitness'] for r in history])[:5]
            a,b=[saved[i][0] for i in rng.choice(best,2,replace=False)]
            mask=np.where(rng.random(len(a))<.5,a,b) ^ (rng.random(len(a))<.04)
        if mask.tobytes() in seen: continue
        seen.add(mask.tobytes())
        scores, values = [],[]
        for tr,ca,known,unk in scenarios:
            model=GpuOvrSVC(C=1,gamma='scale').fit(X[tr][:,mask],y[tr])
            z=model.decision_function(X[np.r_[ca,known,unk]][:,mask])
            u=normalize(confidence(z),len(ca))
            scores.append(u)
            auc=roc_auc_score(np.arange(len(known)+len(unk))>=len(known),u[len(ca):])
            rec,frr=rates(u,len(ca),len(known),.20)
            kpred=model.classes_[z[len(ca):len(ca)+len(known)].argmax(1)]
            acc=np.mean([(kpred[y[known]==c]==c).mean() for c in model.classes_])
            values.append([auc,rec,1-frr,acc])
        means=np.mean(values,axis=0)
        fitness=float(means@[.40,.30,.15,.15])
        history.append(dict(indices=np.flatnonzero(mask).tolist(),fitness=fitness,metrics=means.tolist()))
        saved.append((mask,scores))
        if (j+1)%8==0: print('GA-1',j+1,'masks',flush=True)
    order=np.argsort([-v['fitness'] for v in history])[:P['ensemble']]
    masks=[saved[i][0] for i in order]
    examples=[]
    for t,(tr,ca,known,unk) in enumerate(scenarios):
        prediction=np.mean([saved[i][1][t] for i in order],axis=0)
        contrast=normalize(kernel_contrast(X[tr],X[np.r_[known,unk]],X[ca]),len(ca))
        examples.append((prediction,contrast,len(ca),len(known)))
    levels, plans = {},{}
    for arm in P['arms']:
        grid=[]
        for w in (P['batch_weights'] if arm=='batch' else [0.]):
            for q in P['quantiles']:
                folds=[rates((1-w)*a+w*b,c,k,q) for a,b,c,k in examples]
                r,f=np.mean(folds,axis=0)
                grid.append(dict(q=q,weight=w,recall=float(r),frr=float(f)))
        levels[arm]=grid
        plans[arm]=choose_level(grid)
    models=[GpuOvrSVC(C=1,gamma='scale').fit(X[:,m],y) for m in masks]
    return list(zip(masks,models)),dict(history=history,selected=order.tolist(),grid=levels,plans=plans,
                 binary_fits=len(history)*len(scenarios)*3+len(models)*4)


def infer(models,plans,ref,cal,batch):
    n=len(cal)
    x=np.concatenate([cal,batch])
    margins=[model.decision_function(x[:,m]) for m,model in models]
    names=models[0][1].classes_
    pred=names[np.mean(margins,axis=0)[n:].argmax(1)]
    solo=np.mean([normalize(confidence(z),n) for z in margins],axis=0)
    contrast=normalize(kernel_contrast(ref,batch,cal),n)
    result={}
    for arm,plan in plans.items():
        w=plan['weight']
        s=(1-w)*solo+w*contrast
        threshold=float(np.quantile(s[:n],1-plan['q']))
        if not np.isfinite(s).all(): raise ValueError('Non-finite score')
        result[arm]=(s[n:],threshold,np.where(s[n:]>threshold,'Unknown',pred))
    return result
