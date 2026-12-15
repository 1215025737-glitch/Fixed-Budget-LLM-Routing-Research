"""Measure the six CPU training jobs together. Start each measured run from its own seed."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "work"))
from demo import ARCHIVE, UPDATE
from train_and_compare_two_budgets import write_json
from timed_training_worker import measured_run

JOBS = [(dim, seed) for dim in (3, 10) for seed in range(3)]


def worker(folder, dim, seed, barrier, repeats):
    label=f"budget_300_{dim}d_seed_{seed}"
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        for n in range(repeats+1):
            stage="warmup" if n==0 else f"round_{n:02}"
            barrier.wait(timeout=1800)
            path=folder/stage/label
            run=measured_run(ARCHIVE,path,300,dim,seed,gamma=.99,warm=(n==0))
            if (run["episodes"],run["env_steps"],run["gradient_steps"]) != (
                    (25,2500,1500) if n==0 else (500,50000,49000)):
                raise ValueError(f"Incomplete run {path}")
            if not run["reload_verified"] or run["torch_threads"]!=1:
                raise ValueError(f"Verification failed {path}")
            print(stage,label,round(run["wall_s"],2),"s",flush=True)
    except BaseException:
        barrier.abort()
        (folder/(label+".error.txt")).write_text(traceback.format_exc(),encoding="utf-8")
        raise


def cpu():
    if sys.platform=="win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"generated"/"training_timing")
    parser.add_argument("--repeats",type=int,default=3)
    opts=parser.parse_args()
    if opts.repeats<2:
        parser.error("At least two full repetitions are required")
    folder=opts.output.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    write_json(folder/"protocol.json",dict(cpu=cpu(),logical_processors=os.cpu_count(),
        python=platform.python_version(),platform=platform.platform(),
        timer=time.get_clock_info("perf_counter").implementation,device="cpu",
        jobs=JOBS,threads_per_job=1,warmup_episodes_per_job=25,repeats=opts.repeats,
        episodes_per_job=500,budget=300,gamma=.99,validate_every=25,
        started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        source_sha256={s.name:hashlib.sha256(s.read_bytes()).hexdigest()
        for s in (Path(__file__),ROOT/"work/timed_training_worker.py",ROOT/"work/train_and_compare_two_budgets.py",
                  ARCHIVE/"input_bundle/runtime/src/train_dqn.py",ARCHIVE/"input_bundle/runtime/src/dqn_agent.py")}))
    ctx=mp.get_context("spawn")
    barrier=ctx.Barrier(len(JOBS))
    procs=[ctx.Process(target=worker,args=(folder,d,s,barrier,opts.repeats)) for d,s in JOBS]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    if any(p.exitcode for p in procs):
        raise SystemExit("A training job failed. Check *.error.txt in the selected output directory.")
    import summarize_training_time
    summarize_training_time.summarize(folder)


if __name__=="__main__":
    main()
