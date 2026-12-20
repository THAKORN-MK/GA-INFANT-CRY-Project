"""Detection-only sensitivity with the saved models and unchanged calibration rules."""
import argparse
from pathlib import Path
import joblib
import numpy as np

from dual_ga_4 import C, SOURCE, read, verify, table, gpu_info, infer, write_csv


def compare(run):
    receipt=read(run/'complete.json')
    for file,sha in receipt['hashes'].items():
        verify(run/file,sha)
    gpu_info()
    features=np.load(run/'features.npy')
    rows=table(run/'snapshot'/SOURCE.name)
    out=[]
    for h in C['labels']:
        folder=run/h
        split=read(folder/'split.json')
        ids=split['evaluation']
        models=joblib.load(folder/'models.joblib')
        plans=read(folder/'search.json')['plans']
        tr,ca=features[split['train']],features[split['calibration']]
        x=features[ids]
        original={k:np.array(read(folder/k/'decision.json')['prediction']) for k in plans}
        for seed in [401,402,403,404,405]:
            partition=np.array_split(np.random.default_rng(seed).permutation(len(ids)),5)
            labels={k:np.full(len(ids),'',dtype='<U32') for k in plans}
            for ix in partition:
                result=infer(models,plans,tr,ca,x[ix])
                for arm,(_,_,pred) in result.items():
                    labels[arm][ix]=pred
            np.testing.assert_array_equal(labels['solo'],original['solo'])
            truth=np.array([rows[i]['label']==h for i in ids])
            batch=labels['batch']=='Unknown'
            old=original['batch']=='Unknown'
            out.append(dict(hidden=h,seed=seed,min_size=min(map(len,partition)),max_size=max(map(len,partition)),
                        full_recall=float(old[truth].mean()),small_recall=float(batch[truth].mean()),
                        full_frr=float(old[~truth].mean()),small_frr=float(batch[~truth].mean()),
                        changed=int((old!=batch).sum())))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trusted_run',type=Path)
    parser.add_argument('csv_path',type=Path)
    args=parser.parse_args()
    write_csv(args.csv_path,compare(args.trusted_run))
