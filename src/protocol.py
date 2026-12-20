"""Read-only input checks and reproducible stage-2 leave-one-class-out plan."""
import argparse, csv, hashlib, json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/protocol.json"
C = json.loads(CONFIG.read_text(encoding="utf8"))
AUDIO = ROOT.parent / "data_set_dbl_split/train"
SOURCE = ROOT / "manifests/source_fold_assignments.csv"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")

def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def audit():
    if digest(SOURCE) != C["manifest_sha256"]:
        raise ValueError("Source manifest differs from pinned SHA-256.")
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen, paths, groups = set(), set(), {}
    for r in rows:
        rel = Path(r["relative_path"])
        p = (AUDIO / rel).resolve()
        label, fold, group = r["label"], int(r["validation_fold"]), r["group_id"]
        if (not p.is_relative_to(AUDIO.resolve()) or rel.parts[0] != label
            or label not in C["labels"] or fold not in range(1,6)
            or r["source_dataset"] != "infantcry_dbl" or not r["record_id"]
            or r["record_id"] in seen or p in paths):
            raise ValueError(f"Invalid source record: {r['record_id']}")
        h = digest(p)
        if h != r["sha256"] or group != "sha256:"+h or groups.setdefault(group,(label,fold)) != (label,fold):
            raise ValueError(f"Hash, label or fold conflict: {rel}")
        paths.add(p); seen.add(r["record_id"])
    return rows

def role(r, hidden):
    if r["label"] == hidden:
        return "unknown_eval"
    f = int(r["validation_fold"])
    if f in C["inner_folds"]: return "search_train"
    if f == C["calibration_fold"]: return "known_calibration"
    if f == C["known_eval_fold"]: return "known_eval"
    raise ValueError(f)

def plan(rows):
    out = []
    for h in C["labels"]:
        for r in rows:
            out.append(dict(hidden_class=h, role=role(r,h), **{k:r[k] for k in
                ("record_id","relative_path","label","validation_fold","group_id","sha256")}))
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="Create immutable plan files")
    args = parser.parse_args()
    rows = audit()
    records = plan(rows)
    summary = dict(protocol=C["version"], manifest_sha256=digest(SOURCE),config_sha256=digest(CONFIG),
        python=sys.version,records=len(rows), groups=len(set(r["group_id"] for r in rows)),
        classes=dict(Counter(r["label"] for r in rows)), roles={h:dict(Counter(r["role"] for r in records
        if r["hidden_class"]==h)) for h in C["labels"]})
    if args.save:
        folder=ROOT/"manifests"/C["version"]
        folder.mkdir(parents=True,exist_ok=False)
        write_csv(folder/"assignments.csv", records)
        summary["assignments_sha256"]=digest(folder/"assignments.csv")
        save_json(folder/"audit.json",summary)
    print(json.dumps(summary,indent=2))
