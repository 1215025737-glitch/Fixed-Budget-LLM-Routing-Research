"""One real HellaSwag episode, length-based reserve policy. Python standard library."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "work/github_final_archive_20261118/七模型路由实验_最终版_20261117"
UPDATE = ROOT / "outputs/预算300_gamma099_严格从头重训17策略比较"
OUT = ROOT / "generated"


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, records):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load(split):
    if split == "test":
        repo = ARCHIVE / "v5_reference"
        probs = read(ARCHIVE / "text_routing_tuned_test/recorded_test/predictions.json")["length"]
    elif split == "val":
        repo = ARCHIVE / "input_bundle/runtime"
        probs = read(ARCHIVE / "text_routing_tuned_test/features/val_length.json")
    else:
        raise ValueError(split)
    plan = read(repo / f"artifacts/protocol/{split}_episodes.json")["episodes"]
    data = {}
    with (repo / f"data/{split}.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            r = json.loads(line)
            data[r["sample_id"]] = r
    return data, probs, plan


def choose(budget, remaining, costs, prediction, q=None, alpha=0.0):
    affordable = [i for i, c in enumerate(costs) if c <= budget]
    if not affordable:
        return None
    reserve = (remaining - 1) * min(costs)
    legal = [i for i in affordable if budget - costs[i] >= reserve] or affordable
    if q is None:
        q = [0.] * len(costs)
    lo, hi = min(q[i] for i in legal), max(q[i] for i in legal)

    def key(i):
        scaled = (q[i] - lo) / (hi - lo) if hi > lo else 0.
        return prediction[i] - 0.15 * costs[i] + alpha * scaled, -costs[i], -i

    return max(legal, key=key)


def main():
    cfg = read(UPDATE / "training_runs/budget_300_10d_seed_0/config.json")
    data, probs, plan = load("test")
    ep = plan[0]
    ids = ep["sample_ids"]
    assert len(set(ids)) == len(ids) == 100
    budget = cfg["budget"]
    trace = []
    for t, sid in enumerate(ids):
        # Only the prediction and public state enter the action choice.
        action = choose(budget, len(ids) - t, cfg["costs"], probs[sid])
        name = cfg["models"][action] if action is not None else "SKIP"
        cost = cfg["costs"][action] if action is not None else 0
        reward = data[sid]["scores"][name] if action is not None else 0
        budget -= cost
        assert budget >= 0
        trace.append(dict(step=t + 1, sample_id=sid, model=name, cost=cost,
                          remaining=budget, correct=int(reward)))
    ref, = [r for r in rows(UPDATE / "test_episode_results.csv")
            if r["method"] == "length_reserve_rule" and r["episode_id"] == ep["episode_id"]]
    correct = sum(x["correct"] for x in trace)
    spent = cfg["budget"] - budget
    if (correct, spent) != (float(ref["correct"]), float(ref["cost"])):
        raise ValueError("Episode differs from the archive")
    write("demo.csv", trace)
    print(f"PASS {ep['episode_id']} | {correct}/100 | cost={spent:.1f}/300 | remaining={budget:.1f}")


if __name__ == "__main__":
    main()
