"""Write a token-budget leaderboard with an explicit completion audit."""

import csv
from statistics import mean

from protocol import rank, save_json


RANK_FIELDS = (
    "rank", "method", "model", "correct", "accuracy", "served", "served_fraction",
    "skipped", "max_served_in_episode", "mean_full_episodes", "tokens_charged",
    "reported_tokens", "held_tokens", "budget_utilization", "unused_tokens",
    "oracle_gap", "coverage", "observed_cost_cny",
)


def audit_trace(metrics, trace, count, episode_length, skip):
    if len(trace) != count:
        raise ValueError("Completion audit requires a trace for every question.")
    served_by_episode = [
        sum(event["action"] != skip for event in trace[start:start + episode_length])
        for start in range(0, count, episode_length)
    ]
    served = sum(served_by_episode)
    if served != metrics["served"]:
        raise ValueError("The count of selected models differs from the served metric.")
    return dict(served_fraction=served / count, skipped=count - served,
                served_by_episode=served_by_episode, max_served_in_episode=max(served_by_episode),
                full_episodes=served_by_episode.count(episode_length))


def audit_fixed_models(rows, models, methods, episode_length, budget):
    result = {}
    for index, model in enumerate(models):
        name = f"fixed_{index}"
        method = methods[name]
        per_episode_full_cost = [
            sum(row.fees[index] for row in rows[start:start + episode_length])
            for start in range(0, len(rows), episode_length)
        ]
        minimum_full_cost = min(per_episode_full_cost)
        result[name] = dict(
            model=model, served=method["served"], served_fraction=method["served_fraction"],
            max_served_in_episode=method["max_served_in_episode"],
            mean_full_episodes=method["mean_full_episodes"],
            min_full_episode_charged_tokens=minimum_full_cost,
            episodes_within_budget_if_answering_all=sum(cost <= budget for cost in per_episode_full_cost),
        )
    return result


def write_csv(path, fields, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def write_report(directory, protocol, split, rows, methods, traces, oracle, oracle_trace, **metadata):
    count = len(rows)
    episode_length = protocol["episode_length"]
    if not count or count % episode_length or methods.keys() != traces.keys():
        raise ValueError("The leaderboard requires complete episodes and matching policy traces.")
    models = list(protocol["models"])
    seeds = list(protocol["seeds"])
    budget = protocol["budget_per_episode_tokens"]
    skip = len(models)
    audited = {}
    for name, metrics in methods.items():
        if [result["seed"] for result in metrics["seeds"]] != seeds:
            raise ValueError(f"The leaderboard expected the frozen seed order for {name}.")
        runs = [
            dict(result, **audit_trace(result, traces[name][str(result["seed"])], count, episode_length, skip))
            for result in metrics["seeds"]
        ]
        if metrics["served"] != mean(run["served"] for run in runs):
            raise ValueError(f"The overall served count differs from the seed average for {name}.")
        audited[name] = dict(
            metrics, seeds=runs, served_fraction=mean(run["served_fraction"] for run in runs),
            skipped=mean(run["skipped"] for run in runs),
            max_served_in_episode=max(run["max_served_in_episode"] for run in runs),
            mean_full_episodes=mean(run["full_episodes"] for run in runs),
        )
    audited_oracle = dict(oracle, **audit_trace(oracle, oracle_trace, count, episode_length, skip))
    fixed = audit_fixed_models(rows, models, audited, episode_length, budget)
    ranking = rank(audited)
    episodes = count // episode_length
    summary = dict(
        metadata, split=split, models=models, seeds=seeds, question_count=count,
        budget_per_episode_tokens=budget, episode_length=episode_length, episodes=episodes,
        total_budget_tokens=budget * episodes,
        ranking=ranking, methods=audited, fixed_model_completion=fixed, oracle_dp=audited_oracle,
    )
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "summary.json", summary)
    save_json(directory / "evaluation_traces.json", dict(methods=traces, oracle_dp=oracle_trace))
    write_csv(directory / "ranking.csv", RANK_FIELDS, (
        dict(rank=position, method=name, model=fixed.get(name, {}).get("model", ""),
             **{key: audited[name][key] for key in RANK_FIELDS[3:]})
        for position, name in enumerate(ranking, 1)
    ))
    fields = ("method", "model", "served", "served_fraction", "max_served_in_episode", "mean_full_episodes",
              "min_full_episode_charged_tokens", "episodes_within_budget_if_answering_all")
    write_csv(directory / "fixed_model_coverage.csv", fields, (
        dict(method=name, **audit) for name, audit in fixed.items()
    ))
    for position, name in enumerate(ranking, 1):
        method = audited[name]
        print(f"{split} {position:2d} {name:20s} {method['correct']:6.2f}/{count} correct, "
              f"{method['served_fraction']:7.2%} served, {method['tokens_charged']:8.2f} tokens", flush=True)
    print(f"{split} Oracle DP (offline) {audited_oracle['correct']:6.2f}/{count} correct", flush=True)
    return summary
