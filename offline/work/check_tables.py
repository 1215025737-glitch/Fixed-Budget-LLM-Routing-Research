"""Check table 2, table 3 and the paired comparisons in table 4."""
from collections import defaultdict
from statistics import mean, stdev
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import ARCHIVE, UPDATE, OUT, rows, write, read


def main():
    old = {r["method"]: r for r in rows(ARCHIVE / "results/final_ranking.csv")}
    names = {"dqn_reserve": "dqn_reserve_tuned", "dqn": "dqn_v1",
             "length_reserve_dqn": "dqn_reserve_guided", "text_reserve_dqn": "text_reserve_guided_DQN"}
    data = defaultdict(list)
    keys = set()
    for r in rows(UPDATE / "test_episode_results.csv"):
        keys.add((r["method"], r["seed"], r["episode_id"]))
        assert 0 <= float(r["cost"]) <= 300 and float(r["correct"]) == round(100*float(r["score"]), 8)
        data[r["method"]].append(r)
    assert len(keys) == sum(map(len, data.values())) == 620 and len(data) == 17
    result = []
    for ref in rows(UPDATE / "test_17_strategies.csv"):
        m = ref["method"]
        group = data[m]
        seeds = sorted(set(r["seed"] for r in group))
        assert len(seeds) == int(ref["groups"])
        for seed in seeds:
            assert {r["episode_id"] for r in group if r["seed"] == seed} == {f"test_{i:02}" for i in range(20)}
        means = [mean(float(r["score"]) for r in group if r["seed"] == seed) for seed in seeds]
        vals = dict(score=mean(means), mean_cost=mean(float(r["cost"]) for r in group),
                    coverage=mean(float(r["coverage"]) for r in group))
        if len(means)>1:
            vals["seed_std"] = stdev(means)
        assert all(abs(float(ref[k])-v)<1e-10 for k,v in vals.items()), m
        result.append(dict(rank=ref["rank"], method=m,
            classroom_pct=100*float(old[names.get(m,m)]["score"]), updated_pct=100*vals["score"],
            sd_pp=100*vals["seed_std"] if "seed_std" in vals else "",
            coverage_pct=100*vals["coverage"], mean_cost=vals["mean_cost"]))
    assert len(result)==17 and all(r["updated_pct"]>=t["updated_pct"] for r,t in zip(result,result[1:]))
    write("table3.csv",result)
    cfg=read(UPDATE / "training_runs/budget_300_10d_seed_0/config.json")
    byname={r["method"]:r for r in result}
    fixed=[]
    for i,name in enumerate(cfg["models"]):
        cost=cfg["costs"][i]
        fixed.append(dict(model=name,cost=cost,max_answers=min(100,int(300//cost)),
                          accuracy_pct=byname[f"fixed_{i}"]["updated_pct"]))
    write("table2.csv",fixed)
    lookup={(r["dataset"],r["contrast"]):r for r in rows(OUT/"paired_contrasts.csv")}
    expected = [
        ("HellaSwag historical","Pure DQN",20,2.05,1.32,2.73),
        ("HellaSwag historical","Pure DQN vs length rule: change in gap",20,1.45,.42,2.48),
        ("HellaSwag historical","Length hybrid",20,.67,-.02,1.40),
        ("HellaSwag historical","Updated text hybrid vs updated text rule",20,.83,.30,1.42),
        ("HellaSwag development","Pure DQN: gamma 0.99 vs 1",20,.30,-.40,1.02),
        ("mmlu","Updated text hybrid vs updated text rule",30,1.03,.64,1.42),
        ("mmlu","Pure DQN: gamma 0.99 vs 1",30,3.71,2.98,4.47),
        ("mmlu","Length hybrid",30,-1.66,-2.34,-.97),
        ("winogrande","Pure DQN",12,-.22,-1.47,1.14),
        ("arc-challenge","Pure DQN",14,-.55,-1.57,.55)]
    final=[]
    for task,comparison,n,*values in expected:
        r=lookup[task,comparison]
        assert int(r["episodes"])==n
        got=[float(r[k]) for k in ("difference_pp","ci95_lo_pp","ci95_hi_pp")]
        assert all(abs(a-b)<.005001 for a,b in zip(got,values)), (comparison,got)
        final.append(dict(r,questions=n*100))
    write("table4.csv",final)
    print("PASS tables 2-4 | 620 episode rows, 17 policies, 10 paired comparisons")


if __name__=="__main__":
    main()
