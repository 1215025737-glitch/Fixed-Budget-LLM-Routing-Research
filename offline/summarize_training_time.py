"""Verify the training logs and make compact, portable per-run and per-round timing tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from demo import UPDATE, read, rows
from work.train_and_compare_two_budgets import write_csv


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest_check(folder, name):
    actual = folder / name
    baseline = UPDATE / folder.name / name
    if not baseline.is_file():
        baseline = UPDATE / "training_runs" / folder.name / name
    return sha(actual) == sha(baseline)


def consume(path, index, d, seed):
    info = read(path / "run.json")
    config = read(path / "config.json")
    count = 500 if index else 25
    phases = rows(path / "phases.csv")
    require(len(phases)==count==info["episodes"], f"episodes {path}")
    require((info["state_dim"],info["seed"],info["warmup"])==(d,seed,index==0),f"job identity {path}")
    require(config["dqn"]["gamma"]==.99 and info["budget"]==300 and config["episode_length"]==100,
            f"configuration {path}")
    require(info["reload_verified"] and not info["test_data_read"] and info["torch_threads"]==1,
            f"reload or environment {path}")
    require(sha(path/"config.json")==info["config_sha256"],f"config checksum {path}")
    require(sha(path/"best.pt")==info["checkpoint_sha256"],f"checkpoint checksum {path}")
    require(info["gradient_steps"]==count*100-1000 and info["env_steps"]==count*100,f"steps {path}")
    a,b=info["start_ns"],info["end_ns"]
    t=a
    train_ns=val_ns=0
    for i,phase in enumerate(phases,1):
        x,y=int(phase["train_start_ns"]),int(phase["train_end_ns"])
        v=int(phase["validation_ns"])
        require(int(phase["episode"])==i and int(phase["requests"])==100, f"episode id {path}")
        require(int(phase["updates"])==(0 if i<=10 else 100), f"updates {path}")
        require(t<=x<y<=b and (v>0)==(i%25==0),f"timer order {path}")
        train_ns+=y-x
        val_ns+=v
        t=y+v
    require(t<=b and train_ns+val_ns<=b-a,f"time budget {path}")
    for key,duration in (("train_s",train_ns),("validation_s",val_ns),("wall_s",b-a)):
        require(abs(duration/1e9-info[key])<1e-7,f"{key} {path}")
    archived=UPDATE/"training_runs"/path.name
    reference=read(archived/"run.json")
    if index:
        require(config==read(archived/"config.json"),f"not the report config {path}")
    check_val=[json.loads(x) for x in (path/"validation.jsonl").read_bytes().splitlines()]
    require([x["episode"] for x in check_val]==list(range(25,count+1,25)),f"validation cycle {path}")
    require(all(len(r["episode_results"])==20 for r in check_val),f"validation size {path}")
    matches=[json.loads(x) for x in (archived/"validation.jsonl").read_bytes().splitlines()][:count//25]
    # Compare the actual data rather than assuming identical binary serialization.
    val_same=all(x["episode_results"]==y["episode_results"] for x,y in zip(matches,check_val,strict=True))
    with (path/"train.jsonl").open(encoding="utf8") as f:
        trains=[json.loads(line) for line in f]
    require(len(trains)==count and all(0<=r["spent_cost"]<=300 and r["requests"]==100 for r in trains),
            f"training budget {path}")
    with (path/"loss.jsonl").open("rb") as f:
        require(sum(1 for line in f)==info["gradient_steps"], f"loss count {path}")
    return dict(round=index,state_dim=d,seed=seed,episodes=count,env_steps=info["env_steps"],
                updates=info["gradient_steps"],start_ns=a,end_ns=b,train_s=train_ns/1e9,
                validation_s=val_ns/1e9,reload_s=info["reload_s"],setup_s=info["setup_s"],
                logging_and_other_s=(b-a-train_ns-val_ns)/1e9-info["reload_s"]-info["setup_s"],
                wall_s=(b-a)/1e9,best_episode=info["best"]["episode"],
                best_validation=info["best"]["mean_reward_per_request"],reload_ok=info["reload_verified"],
                same_validation_scores=val_same,same_best=info["best"]==reference["best"] if index else "",
                same_training_log=digest_check(path,"train.jsonl") if index else "",
                same_checkpoint=info["checkpoint_sha256"]==reference["checkpoint_sha256"] if index else "",
                checkpoint_sha256=info["checkpoint_sha256"],config_sha256=info["config_sha256"],
                torch_version=info["torch_version"])


def summarize(folder, limit=None):
    protocol=read(folder/"protocol.json")
    n=protocol["repeats"] if limit is None else limit
    require(0<=n<=protocol["repeats"],"invalid limit")
    jobs=[]
    previous_end=0
    for i in range(n+1):
        name="warmup" if not i else f"round_{i:02}"
        group=[consume(folder/name/f"budget_300_{d}d_seed_{s}",i,d,s)
               for d in (3,10) for s in range(3)]
        require(min(r["start_ns"] for r in group)>=previous_end,f"rounds overlap at {i}")
        previous_end=max(r["end_ns"] for r in group)
        jobs.extend(group)
    if limit is not None:
        print(f"Checked {len(jobs)} jobs through round {n}")
        return
    write_csv(folder/"jobs.csv",jobs)
    aggregate(folder)


def aggregate(folder):
    """Recompute summaries using only the flat timing records distributed with the report."""
    jobs=rows(folder/"jobs.csv")
    n=read(folder/"protocol.json")["repeats"]
    require(n>=2 and len(jobs)==6*(n+1), "unexpected size")
    batches=[]
    for i in range(n+1):
        group=[r for r in jobs if int(r["round"])==i]
        require({(int(r["state_dim"]),int(r["seed"])) for r in group}==
                {(d,s) for d in (3,10) for s in (0,1,2)},f"job keys {i}")
        if not i:
            continue
        # Wall is the span of the whole parallel batch, not the sum of worker times.
        wall=(max(int(r["end_ns"]) for r in group)-min(int(r["start_ns"]) for r in group))/1e9
        rec=dict(round=i,batch_wall_s=wall)
        for dim in ("3","10"):
            for col in ("train_s","validation_s","reload_s","wall_s"):
                rec[f"d{dim}_mean_{col}"]=mean(float(r[col]) for r in group if r["state_dim"]==dim)
        batches.append(rec)
    write_csv(folder/"rounds.csv",batches)
    summary=[]
    for key in list(batches[0])[1:]:
        vals=[r[key] for r in batches]
        summary.append(dict(metric=key,repeats=n,mean_s=mean(vals),sample_sd_s=stdev(vals),
                            min_s=min(vals),max_s=max(vals)))
        print(f"{key}: {mean(vals):.3f} +/- {stdev(vals):.3f} s")
    write_csv(folder/"summary.csv",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--from-jobs",action="store_true")
    parser.add_argument("--check-through",type=int)
    args=parser.parse_args()
    if args.from_jobs:
        aggregate(args.folder)
    else:
        summarize(args.folder,args.check_through)
