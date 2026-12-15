"""Check the portable raw timers and regenerate all training timing aggregates without PyTorch."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import math
import shutil

from demo import ARCHIVE, ROOT, UPDATE, read, rows
from summarize_training_time import aggregate, require


def verify(source, target):
    source=Path(source).resolve()
    target=Path(target).resolve()
    require(target!=source, "Keep the distributed measurements unchanged")
    target.mkdir(parents=True,exist_ok=True)
    config=read(source/"protocol.json")
    for f in (ROOT/"benchmark_train.py",ROOT/"work/timed_training_worker.py",
              ROOT/"work/train_and_compare_two_budgets.py",ARCHIVE/"input_bundle/runtime/src/train_dqn.py",
              ARCHIVE/"input_bundle/runtime/src/dqn_agent.py"):
        require(hashlib.sha256(f.read_bytes()).hexdigest()==config["source_sha256"][f.name], f.name)
    groups=defaultdict(list)
    for r in rows(source/"phases.csv"):
        groups[(int(r["round"]),int(r["state_dim"]),int(r["seed"]))].append(r)
    keys={(n,d,s) for n in range(config["repeats"]+1) for d,s in config["jobs"]}
    require(keys==set(groups),"missing or unexpected timing records")
    records=rows(source/"jobs.csv")
    require(len(records)==len(keys),"number of job summaries")
    bounds=defaultdict(list)
    for j in records:
        n,d,s=(int(j[k]) for k in ("round","state_dim","seed"))
        series=groups.pop((n,d,s))
        expected=config["episodes_per_job"] if n else config["warmup_episodes_per_job"]
        require(len(series)==expected==int(j["episodes"]),"length")
        require(j["reload_ok"]=="True","checkpoint reload")
        a,b=int(j["start_ns"]),int(j["end_ns"])
        bounds[n].append((a,b))
        end=a
        core=validation=0
        for i,r in enumerate(series,1):
            start,stop,v=(int(r[k]) for k in ("train_start_ns","train_end_ns","validation_ns"))
            require(int(r["episode"])==i and end<=start<stop<=b,"timer order")
            require(int(r["requests"])==100 and int(r["updates"])==(100 if i>10 else 0),"step count")
            require(v>=0 and (v>0)==(i%25==0),"validation cycle")
            core+=stop-start
            validation+=v
            end=stop+v
        require(end<=b,"last validation")
        for metric,value in (("train_s",core),("validation_s",validation),("wall_s",b-a)):
            require(abs(float(j[metric])-value/1e9)<1e-7,f"mismatch in {metric}")
        if n:
            p=UPDATE/"training_runs"/f"budget_300_{d}d_seed_{s}"
            require(j["config_sha256"]==hashlib.sha256((p/"config.json").read_bytes()).hexdigest(),"config")
            old=read(p/"run.json")
            if j["same_best"]=="True":
                require(int(j["best_episode"])==old["best"]["episode"] and
                        abs(float(j["best_validation"])-old["best"]["mean_reward_per_request"])<1e-10,"best")
    require(not groups,"unmatched jobs")
    for n in range(1,config["repeats"]+1):
        require(max(e for a,e in bounds[n-1])<=min(a for a,e in bounds[n]),"overlapping rounds")
    for name in ("jobs.csv","protocol.json"):
        shutil.copyfile(source/name,target/name)
    aggregate(target)
    for name in ("rounds.csv","summary.csv"):
        left,right=rows(source/name),rows(target/name)
        for orig,new in zip(left,right,strict=True):
            require(orig.keys()==new.keys(),name)
            for k in orig:
                if k=="metric":
                    require(orig[k]==new[k],name)
                else:
                    require(math.isclose(float(orig[k]),float(new[k]),abs_tol=1e-9,rel_tol=1e-10),name)
    print(f"PASS {len(records)} jobs including warm-up, {config['repeats']} timed rounds, raw timings and summaries")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"reference/training_timing")
    parser.add_argument("--out",type=Path,default=ROOT/"generated/verified_training_timing")
    args=parser.parse_args()
    verify(args.source,args.out)
