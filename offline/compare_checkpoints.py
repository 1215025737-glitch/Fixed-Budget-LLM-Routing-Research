"""Check contents inside PyTorch ZIP files independently of outer archive naming."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import argparse

from demo import UPDATE, rows
from work.train_and_compare_two_budgets import write_csv


def fingerprint(path):
    # No pickle execution is needed. Check metadata and every tensor storage.
    with ZipFile(path) as f:
        members={}
        for name in f.namelist():
            if name.endswith("/"):
                continue
            relative=name.split("/",1)[-1]
            if relative in members:
                raise ValueError("Duplicate archive member: "+relative)
            members[relative]=hashlib.sha256(f.read(name)).hexdigest()
    tensors={k:v for k,v in members.items() if k.startswith("data/")}
    if not tensors or "data.pkl" not in members:
        raise ValueError(f"Unexpected torch checkpoint format: {path}")
    def h(obj):
        return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
    return h(members),h(tensors),members["data.pkl"]


def digest(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()


def compare(folder):
    records=[]
    for row in rows(folder/"jobs.csv"):
        i=int(row["round"])
        if not i:
            continue
        name=f"budget_300_{row['state_dim']}d_seed_{row['seed']}"
        ref=UPDATE/"training_runs"/name
        new=folder/f"round_{i:02}"/name
        a,b=ref/"best.pt",new/"best.pt"
        first,second=fingerprint(a),fingerprint(b)
        records.append(dict(round=i,state_dim=row["state_dim"],seed=row["seed"],
                    original_file_sha256=digest(a),retrained_file_sha256=digest(b),
                    archive_equal=digest(a)==digest(b),payload_equal=first==second,
                    tensor_storages_equal=first[1]==second[1],pickle_equal=first[2]==second[2],
                    original_payload_sha256=first[0],retrained_payload_sha256=second[0],
                    train_equal=digest(ref/"train.jsonl")==digest(new/"train.jsonl"),
                    validation_equal=digest(ref/"validation.jsonl")==digest(new/"validation.jsonl"),
                    loss_equal=digest(ref/"loss.jsonl")==digest(new/"loss.jsonl")))
    write_csv(folder/"checkpoint_checks.csv",records)
    print("Checkpoint comparison against the classroom follow-up archive")
    for k in ("archive_equal","payload_equal","tensor_storages_equal","pickle_equal","train_equal",
              "validation_equal","loss_equal"):
        print(k, sum(r[k] for r in records),"/",len(records))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    compare(parser.parse_args().folder)
