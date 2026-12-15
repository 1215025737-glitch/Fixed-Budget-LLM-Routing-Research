"""Recompute the routing decisions without distributing questions or labels."""
from demo import ROOT, ARCHIVE, UPDATE, choose, read, rows, write


def main():
    cfg = read(UPDATE / "training_runs/budget_300_10d_seed_0/config.json")
    ep = read(ARCHIVE / "v5_reference/artifacts/protocol/test_episodes.json")["episodes"][0]
    ids = ep["sample_ids"]
    probs = read(ARCHIVE / "text_routing_tuned_test/recorded_test/predictions.json")["length"]
    ref = rows(ROOT / "reference/demo_actions.csv")
    budget = cfg["budget"]
    if len(ids) != 100 or len(set(ids)) != 100:
        raise ValueError("Unexpected episode")
    trace = []
    for t, sid in enumerate(ids):
        action = choose(budget, len(ids) - t, cfg["costs"], probs[sid])
        name = cfg["models"][action] if action is not None else "SKIP"
        cost = cfg["costs"][action] if action is not None else 0
        budget -= cost
        if budget < 0:
            raise ValueError("Over budget")
        trace.append(dict(step=t + 1, sample_id=sid, model=name, cost=cost, remaining=budget))
    for got, wanted in zip(trace, ref, strict=True):
        if {k: str(v) for k,v in got.items()} != wanted:
            raise ValueError(f"Action mismatch at step {got['step']}")
    write("demo_actions.csv", trace)
    print(f"PASS {ep['episode_id']} | 100 actions | cost={cfg['budget'] - budget:.1f}/300 | remaining={budget:.1f}")


if __name__ == "__main__":
    main()
