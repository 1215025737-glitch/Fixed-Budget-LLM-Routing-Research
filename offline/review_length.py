"""Replay the post-hoc, length-only Q-input check in section 3.2."""
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from demo import ARCHIVE, UPDATE, load, read, rows, write

runtime = ARCHIVE / "input_bundle/runtime"
sys.path[:0] = [str(Path(__file__).parent / "work"), str(runtime), str(runtime / "src"),
                str(ARCHIVE / "text_routing_tuned_test"), str(ARCHIVE / "input_bundle/复习依据")]
import torch
from src.dqn_agent import DQNAgent
from train_and_compare_two_budgets import replay_guided, ALPHAS
from score_hellaswag_replay import paired_summary


def agents():
    result = []
    torch.set_num_threads(1)
    for seed in range(3):
        folder = UPDATE / f"training_runs/budget_300_10d_seed_{seed}"
        cfg = read(folder / "config.json")
        meta = read(folder / "run.json")
        path = folder / "best.pt"
        if sha256(path.read_bytes()).hexdigest() != meta["checkpoint_sha256"]:
            raise ValueError(f"Weight hash mismatch for seed {seed}")
        assert cfg["dqn"]["gamma"] == .99 and cfg["budget"] == 300
        agent = DQNAgent(cfg, config_sha256=meta["config_sha256"], seed=seed, device="cpu")
        agent.load(path, cfg)
        result.append((cfg,agent))
    return result


def evaluate(models,split,alphas):
    data,prob,plan = load(split)
    records = SimpleNamespace(records_by_id=data)
    assert len(plan)==20 and all(len(e["sample_ids"])==100 for e in plan)
    summary=[]
    details=[]
    for alpha in alphas:
        # Both the Q network and the outer rule see the same length probabilities.
        runs=[replay_guided(cfg,records,{"episodes":plan},agent,prob,prob,.15,alpha)
              for cfg,agent in models]
        for run in runs:
            details.extend(dict(split=split,alpha=alpha,**r) for r in run)
        totals=[sum(r["correct"] for r in run) for run in runs]
        summary.append(dict(split=split,alpha=alpha,seed0=totals[0],seed1=totals[1],
                            seed2=totals[2],score_pct=mean(totals)/20,
                            mean_cost=mean(r["cost"] for run in runs for r in run)))
    return summary,details


def main():
    models=agents()
    val,vd=evaluate(models,"val",ALPHAS)
    winner=min(val,key=lambda r:(-r["score_pct"],r["mean_cost"],r["alpha"]))["alpha"]
    if winner != .20:
        raise ValueError(f"Unexpected validation choice {winner}")
    test,td=evaluate(models,"test",[.10,winner])
    recorded=rows(UPDATE / "test_episode_results.csv")
    baseline={r["episode_id"]:float(r["correct"]) for r in recorded if r["method"]=="length_reserve_rule"}
    previous={(int(float(r["seed"])),r["episode_id"]):float(r["correct"]) for r in recorded
              if r["method"]=="length_reserve_dqn"}
    assert len(previous)==60 and len(baseline)==20
    assert all(previous[r["seed"],r["episode_id"]]==r["correct"] for r in td if r["alpha"]==.10)
    comparisons=[]
    for row in test:
        alpha=row["alpha"]
        diff=[]
        for eid in sorted(baseline):
            y=[r["correct"] for r in td if r["alpha"]==alpha and r["episode_id"]==eid]
            assert len(y)==3
            diff.append(mean(y)-baseline[eid])
        stats=paired_summary(diff)
        lo,hi=stats["paired_95_percent_bootstrap_interval_pp"]
        point=stats["difference_pp"]
        # Remove negative zero caused by subtracting floats.
        lo=0.0 if abs(lo)<1e-12 else lo
        comparisons.append(dict(row,delta_pp=point,ci_lo_pp=lo,ci_hi_pp=hi))
        print(f"alpha={alpha:.2f} test={row['score_pct']:.2f}% gain={point:.2f} pp [{lo:.2f}, {hi:.2f}]")
    expected=[(65.60,.20,.00,.40),(65.70,.30,.07,.53)]
    for item,ref in zip(comparisons,expected,strict=True):
        got=[item[k] for k in ("score_pct","delta_pp","ci_lo_pp","ci_hi_pp")]
        assert all(abs(a-b)<.005 for a,b in zip(got,ref))
    write("length_validation.csv",val)
    write("length_test.csv",comparisons)
    write("length_episodes.csv",vd+td)
    print("PASS exploratory replay, 5 validation weights, 2 historical test weights")


if __name__=="__main__":
    main()
