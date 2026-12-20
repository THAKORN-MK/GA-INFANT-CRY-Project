"""Replay saved GA-1 predictions on GPU and audit every saved GA-2 partition."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

import adaptive_discovery as ad
from dual_ga_4 import P, BASE, C, SOURCE, read, verify, table, gpu_info, partitions, infer
from open_set_4 import choose_level
from verify_dual_ga_3 import check


def validate(out):
    receipt=read(out/'complete.json')
    for f,sha in receipt['hashes'].items():
        verify(out/f,sha)
    print(len(receipt['hashes']),'verified hashes')
    rows=table(out/'snapshot'/SOURCE.name)
    x=np.load(out/'features.npy')
    check(x.shape==(1045,574) and np.isfinite(x).all(),'features')
    all_rows=table(out/'seeds.csv')
    main=table(out/'results.csv')
    check(len(all_rows)==50 and len(main)==10 and main==[r for r in all_rows if r['selected']=='True'],'results')
    gpu_info()
    for h in C['labels']:
        folder=out/h
        split=read(folder/'split.json')
        tr,ca,ev=partitions(rows,h)
        ids=split['evaluation']
        check(split['train']==np.flatnonzero(tr).tolist() and split['calibration']==np.flatnonzero(ca).tolist(),'split')
        check(sorted(ids)==np.flatnonzero(ev).tolist(),'evaluation')
        check([rows[i]['record_id'] for i in ids]==[r['record_id'] for r in table(BASE/h/'predictions.csv')],h)
        plan=read(folder/'search.json')
        models=joblib.load(folder/'models.joblib')
        check(len(plan['history'])==P['ga1_budget'] and len(models)==P['ensemble'],h)
        for idx,(mask,model) in zip(plan['selected'],models):
            check(set(model.classes_)==set(C['labels'])-{h},h)
            check(np.flatnonzero(mask).tolist()==plan['history'][idx]['indices'],h)
        scores=infer(models,plan['plans'],x[tr],x[ca],x[ids])
        truth=np.array([rows[i]['label'] for i in ids])
        target=truth==h
        total=int(target.sum())
        for arm,(s,threshold,pred) in scores.items():
            check(choose_level(plan['grid'][arm])==plan['plans'][arm],arm)
            d=folder/arm
            for f,sha in read(d/'frozen.json').items(): verify(d/f,sha)
            decision=read(d/'decision.json')
            np.testing.assert_allclose(s,decision['scores'],rtol=1e-6,atol=1e-6)
            np.testing.assert_allclose(threshold,decision['threshold'],rtol=1e-6,atol=1e-6)
            np.testing.assert_array_equal(pred,decision['prediction'])
            rejected=pred=='Unknown'
            check(decision['pool']==[rows[i]['record_id'] for i in np.array(ids)[rejected]],arm)
            inpool=target[rejected]
            preds=table(d/'predictions.csv')
            check([r['record_id'] for r in preds]==[rows[i]['record_id'] for i in ids],h)
            np.testing.assert_array_equal(truth,[r['true_label'] for r in preds])
            np.testing.assert_array_equal(pred,[r['prediction'] for r in preds])
            selected=read(d/'selection.json')
            ranks={}
            stats=read(d/'discovery.json')
            reports=read(d/'evaluation.json')
            with np.load(d/'labels.npz') as labels,np.load(d/'resampling.npz') as trials,np.load(d/'coordinates.npz') as data:
                np.testing.assert_array_equal(trials['indices'],ad.subsets(len(inpool),47002,50))
                np.testing.assert_array_equal(trials['validation'],ad.subsets(len(inpool),47001,25))
                for k,rec in stats.items():
                    trace=read(d/f'{k}_trace.json')
                    valid=[r for r in trace if 'validation' in r]
                    check(len(trace)==P['ga2_budget'] and len(valid)==P['shortlist'],k)
                    best=max(valid,key=lambda r:r['validation']['priority'])
                    check(best['gene']==rec['gene'] and best['index']==selected['indices'][k],k)
                    ranks[k]=best['validation']['priority']
                    a=labels[k]
                    z,_=ad.prepare(data['z'],rec['gene'])
                    scores_j=[ad.jaccard(a[ix],b) for ix,b in zip(trials['indices'],trials[k])]
                    check(len(scores_j)==50,k)
                    check(ad.measure(z,a,scores_j,data['z'].shape[1])['groups']==rec['groups'],k)
                    passed=np.zeros(len(a),bool)
                    for g in reports[k]['groups']:
                        c=g['cluster']
                        mask=a==c
                        hits=int(inpool[mask].sum())
                        count=int(mask.sum())
                        good=(g['stable'] and hits*5>=4*count and hits*10>=total
                              and hits*len(a)>count*int(inpool.sum()))
                        check(good==g['qualifies'] and hits==g['hidden_n'] and count==g['size'],k)
                        if good:passed|=mask
                    row,=[r for r in all_rows if r['hidden']==h and r['method']==arm and r['seed']==k]
                    found=int(inpool[passed].sum())
                    check(found==int(row['recovered']) and int(row['members'])==passed.sum(),k)
                    check(float(row['discovery_recall'])==found/total and bool(found)==(row['discovered']=='True'),k)
                    if passed.any():check(float(row['purity'])==found/passed.sum(),k)
                    if k==selected['primary']:
                        np.testing.assert_array_equal(passed,[r['passes']=='True' for r in preds if r['prediction']=='Unknown'])
                        np.testing.assert_array_equal(a,[int(r['cluster']) for r in preds if r['prediction']=='Unknown'])
                        check(row['selected']=='True' and float(row['unknown_recall'])==rejected[target].mean(),k)
                        check(float(row['known_frr'])==rejected[~target].mean(),k)
                        f1=f1_score(truth[~target],pred[~target],labels=sorted(set(C['labels'])-{h}),average='macro',zero_division=0)
                        check(float(row['known_macro_f1'])==f1,k)
            check(max(ranks,key=ranks.get)==selected['primary'],arm)
        print(h,len(ids),'evaluation clips replayed per arm, 10 seed results OK')
    for arm in P['arms']:
        rr=[r for r in main if r['method']==arm]
        summary=receipt['summary'][arm]
        for k in ('unknown_recall','discovery_recall','known_frr','known_macro_f1'):
            np.testing.assert_allclose(summary[k],np.mean([float(r[k]) for r in rr]))
        count=sum(int(r['members']) for r in rr)
        hits=sum(int(r['recovered']) for r in rr)
        check(summary['purity']==(hits/count if count else None),arm)
        check(summary['met']=={k:summary[k] is not None and summary[k]>=v for k,v in P['targets'].items()},arm)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trusted_run',type=Path)
    validate(parser.parse_args().trusted_run)
