"""Repeat the CPU replay of one frozen seed. This does not time training."""
import os
import platform
import sys
from time import perf_counter_ns
from statistics import mean, stdev
from types import SimpleNamespace
from review_length import agents, replay_guided, torch
from demo import load, write


def main():
    cfg,agent=agents()[0]
    data,prob,plan=load("test")
    batch=SimpleNamespace(records_by_id=data)
    manifest={"episodes":plan}

    def run():
        return replay_guided(cfg,batch,manifest,agent,prob,prob,.15,.10)

    def check(out):
        if len(out)!=20 or sum(r["correct"] for r in out)!=1316 or max(r["cost"] for r in out)>300:
            raise ValueError("Unexpected score or cost")

    for _ in range(2):
        check(run())
    results=[]
    for i in range(5):
        start=perf_counter_ns()
        scores=run()
        elapsed=(perf_counter_ns()-start)/1e6
        check(scores)
        results.append(dict(repeat=i+1,elapsed_ms=elapsed,questions=2000,correct=1316,
                            torch_threads=torch.get_num_threads(),torch_version=torch.__version__,
                            python=platform.python_version(),os=platform.system(),cpu=platform.processor(),
                            logical_cpu=os.cpu_count()))
    values=[r["elapsed_ms"] for r in results]
    write("timing_runs.csv",results)
    write("timing_summary.csv",[dict(seed=0,alpha=.10,warmups=2,repeats=len(values),
                                     mean_ms=mean(values),sd_ms=stdev(values),
                                     min_ms=min(values),max_ms=max(values))])
    print(f"CPU 2000-item length hybrid replay: {mean(values):.2f} +/- {stdev(values):.2f} ms")


if __name__=="__main__":
    main()
