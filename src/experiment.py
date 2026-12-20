"""User-triggered paired open-set experiment. Default path does not fit a model."""
import argparse, csv, platform, sys, uuid
from time import perf_counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from protocol import AUDIO,C,CONFIG,ROOT,SOURCE,audit,digest,plan,save_json,write_csv

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    rows=audit()
    folder=ROOT/"manifests"/C["version"]
    import json
    receipt=json.loads((folder/"audit.json").read_text(encoding="utf8"))
    with (folder/"assignments.csv").open(encoding="utf8",newline="") as f:
        if list(csv.DictReader(f))!=plan(rows): raise ValueError("Assignment mismatch")
    if digest(CONFIG)!=receipt["config_sha256"] or digest(folder/"assignments.csv")!=receipt["assignments_sha256"]:
        raise ValueError("Plan/config changed. Create a versioned amendment.")
    if not args.execute:
        print("Preflight passed. 5 hidden-class rounds; all-feature and GA SVM. No feature extraction or fitting.")
        return
    import numpy as np
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.svm import SVC
    from sklearn.metrics import f1_score,roc_auc_score
    from acoustics import extract,NAMES
    from protocol import role
    import joblib,shutil
    out=ROOT/"runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid.uuid4().hex[:10])
    out.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    started_utc=datetime.now(timezone.utc).isoformat()
    print(out,flush=True)
    snap=out/"snapshot"; snap.mkdir()
    for p in [*sorted((ROOT/"src").glob("*.py")),CONFIG,folder/"assignments.csv",folder/"audit.json",ROOT/"requirements.txt",ROOT/"reports/METHODS.md"]:
        shutil.copyfile(p,snap/p.name)
    save_json(out/"environment.json",dict(python=sys.version,platform=platform.platform(),command=sys.argv,
        packages={p:version(p) for p in ("numpy","scipy","librosa","soundfile","soxr","scikit-learn","joblib")},
        snapshot={p.name:digest(p) for p in snap.iterdir()},source_manifest_sha256=digest(SOURCE)))
    X=np.stack([extract(AUDIO/r["relative_path"]) for r in rows])
    y=np.array([r["label"] for r in rows]); folds=np.array([int(r["validation_fold"]) for r in rows])
    def fit(ids,mask):
        model=make_pipeline(StandardScaler(),OneVsRestClassifier(SVC(C=C["svm_C"],gamma=C["svm_gamma"],kernel="rbf")))
        return model.fit(X[ids][:,mask],y[ids])
    results=[]
    for round_id,h in enumerate(C["labels"]):
        print("Hidden class:",h,flush=True)
        d=out/h; d.mkdir()
        roles=np.array([role(r,h) for r in rows])
        tr=roles=="search_train"; cal=roles=="known_calibration"
        ev=(roles=="known_eval")|(roles=="unknown_eval")
        rng=np.random.default_rng(C["seed"]+round_id)
        pop=rng.random((C["population"],len(NAMES)))<0.5
        allmask=np.ones(len(NAMES),dtype=bool)
        cache={}; trace=[]
        for gen in range(C["generations"]):
            ranked=[]
            for mask in pop:
                if not mask.any(): mask[rng.integers(len(mask))]=True
                key=mask.tobytes()
                if key not in cache:
                    scores=[]
                    for f in C["inner_folds"]:
                        train=tr&(folds!=f); valid=tr&(folds==f)
                        pred=fit(train,mask).predict(X[valid][:,mask])
                        scores.append(float(f1_score(y[valid],pred,average="macro",zero_division=0)))
                    cache[key]=scores
                scores=cache[key]
                trace.append(dict(generation=gen+1,mask="".join(mask.astype(int).astype(str)),inner_fold_f1=scores,
                                  mean_f1=float(np.mean(scores)),dimensions=int(mask.sum())))
                ranked.append((float(np.mean(scores)),-int(mask.sum()),mask.copy()))
            ranked.sort(key=lambda t:t[:2],reverse=True)
            if gen+1<C["generations"]:
                elite=[t[2] for t in ranked[:max(2,len(pop)//3)]]
                new=[elite[0].copy()]
                while len(new)<len(pop):
                    a,b=rng.choice(len(elite),2,replace=False)
                    child=np.where(rng.random(len(NAMES))<.5,elite[a],elite[b])
                    child ^= rng.random(len(NAMES))<C["mutation_per_gene"]
                    new.append(child)
                pop=np.array(new)
        save_json(d/"search.json",trace)
        for method,mask in [("all",allmask),("ga",ranked[0][2])]:
            md=d/method; md.mkdir()
            model=fit(tr,mask)
            def scores(ids): return model.decision_function(X[ids][:,mask])
            threshold=float(np.quantile(scores(cal).max(axis=1),C["known_score_quantile"],method="linear"))
            s=scores(ev); mx=s.max(axis=1); rejected=mx<threshold
            pred=np.where(rejected,"Unknown",model.classes_[s.argmax(axis=1)])
            unk=y[ev]==h
            result=dict(hidden=h,method=method,dimensions=int(mask.sum()),threshold=threshold,
                known_macro_f1=float(f1_score(y[ev][~unk],pred[~unk],labels=model.classes_,average="macro",zero_division=0)),
                unknown_recall=float(rejected[unk].mean()),known_false_rejection=float(rejected[~unk].mean()),
                unknown_auroc=float(roc_auc_score(unk,-mx)),known_n=int((~unk).sum()),unknown_n=int(unk.sum()))
            results.append(result)
            save_json(md/"metrics.json",result)
            save_json(md/"features.json",[n for n,keep in zip(NAMES,mask) if keep])
            write_csv(md/"predictions.csv",[dict(record_id=rows[i]["record_id"],true_label=y[i],expected="Unknown" if unk[j] else y[i],
                prediction=pred[j],max_score=float(mx[j])) for j,i in enumerate(np.flatnonzero(ev))])
            joblib.dump(model,md/"scaler_svm.joblib")
    write_csv(out/"results.csv",results)
    save_json(out/"complete.json",dict(rounds=5,comparisons=len(results),started_utc=started_utc,
        ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=perf_counter()-started,
        results_sha256=digest(out/"results.csv")))
if __name__=="__main__": main()
