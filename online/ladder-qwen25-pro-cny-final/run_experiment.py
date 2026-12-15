"""Replay the frozen Qwen2.5 three-model experiment offline."""

import argparse
import csv
import json
from statistics import mean

import joblib
import torch

from budget_replay import BudgetReplay, make_rows
from budgeted_bandit import load_budgeted_bandits
from dqn_agent import DQNAgent
from gpu_dqn import greedy_action
from oracle_dp import evaluate_oracle
from predictors import with_predictions
from protocol import EPISODE_LENGTH, MODELS, ROOT, SEEDS, budget_fields, digest, load_rows, no_overlap, read, read_plan
from strategies import fixed_policy, reserve_mean_policy, reserve_random, static_mixture_policy, uniform_affordable
from tuning_features import transform


POLICIES = ROOT / "artifacts/policies"
PROTOCOL = ROOT / "protocol.json"


def write_json(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return digest(path)


def environment(protocol):
    return BudgetReplay(protocol["budget_per_episode_micro"], protocol["reference_micro"],
                        protocol["output_token_reservations"], tuple(protocol["models"]))


def load_protocol(plan):
    protocol = read(PROTOCOL)
    if (tuple(protocol["models"]) != MODELS or tuple(protocol["seeds"]) != SEEDS
            or protocol["episode_length"] != EPISODE_LENGTH
            or protocol["budget_per_episode_micro"] != plan["budget_per_episode_micro"]):
        raise ValueError("The dataset and routing protocol do not match.")
    for filename, expected in protocol["policy_sha256"].items():
        if digest(ROOT / filename) != expected:
            raise ValueError(f"Frozen policy file differs from the archive: {filename}")
    return protocol


def load_agents(directory, protocol, device):
    config = read(directory / "config.json")
    keys = ("models", "episode_length", "budget_per_episode_micro", "reference_micro", "output_token_reservations")
    if any(config[key] != protocol[key] for key in keys) or config["dqn_seeds"] != protocol["seeds"]:
        raise ValueError(f"Inconsistent budget or model order in {directory.name}.")
    agents = []
    config_sha = digest(directory / "config.json")
    for seed in protocol["seeds"]:
        agent = DQNAgent(config, config_sha256=config_sha, seed=seed, device=device)
        checkpoint = agent.load(directory / f"seed{seed}.pt", config)
        if checkpoint["seed"] != seed:
            raise ValueError(f"Wrong checkpoint seed in {directory.name}.")
        agents.append(agent)
    return agents


def dqn_policy(agent):
    def choose(obs, info, _rng):
        return greedy_action(agent, obs, info["action_mask"])

    return choose


def audit_trace(metrics, trace, rows, env, oracle_correct):
    correct = served = spent = 0
    episode_charges = []
    for index, (row, event) in enumerate(zip(rows, trace, strict=True)):
        episode, offset = divmod(index, env.episode_length)
        if offset == 0:
            remaining = env.budget
        action = event["action"]
        if ((event["id"], event["episode"]) != (row.question["id"], episode)
                or type(action) is not int or not 0 <= action <= env.skip):
            raise ValueError("An action trace does not match its episode and question.")
        fee = reward = 0
        if action != env.skip:
            fee, reward = row.fees[action], row.rewards[action]
            if not 0 <= fee <= row.upper_costs[action] <= remaining:
                raise ValueError("A model action was outside its budget reservation.")
            served += 1
        correct += reward
        spent += fee
        remaining -= fee
        if (fee, reward, remaining) != (event["cost_micro"], event["reward"], event["remaining_micro"]):
            raise ValueError("The archived score or charge differs from its trace.")
        if offset == env.episode_length - 1:
            episode_charges.append(env.budget - remaining)
    if metrics != env.measure(correct, served, spent, len(rows)) or correct > oracle_correct:
        raise ValueError("The replay totals do not reconcile.")
    cap = len(episode_charges) * env.budget
    return dict(metrics, budget_utilization=spent/cap, unused_micro=cap-spent,
                oracle_gap=oracle_correct-correct, observed_pairs=served, coverage=served/(len(rows)*env.skip),
                served_fraction=served/len(rows), per_episode_cost_micro=episode_charges)


def evaluate(protocol, raw, device, policy_dir=POLICIES):
    env = environment(protocol)
    rows = list(make_rows(raw, protocol["output_token_reservations"], env.models))
    feedback = with_predictions(rows, [(0.0,) * env.skip] * len(rows))
    text_dir = policy_dir / "text_dqn"
    predictor = joblib.load(text_dir / "predictor.joblib")
    text = transform("cost", rows, raw, predictor, env.reference)
    bandits, bandit_report = load_budgeted_bandits(policy_dir / "linucb")
    if (bandit_report["model_order"] != protocol["models"]
            or bandit_report["budget_per_episode"] != env.budget
            or bandit_report["episode_length"] != env.episode_length
            or [record["seed"] for record in bandit_report["seeds"]] != protocol["seeds"]):
        raise ValueError("The saved LinUCB policy differs from the experiment.")

    def shared(policy, deterministic=True):
        return feedback, [policy] * len(SEEDS), deterministic

    methods = {f"fixed_{i}": shared(fixed_policy(i)) for i in range(env.skip)}
    methods.update(
        uniform_affordable=shared(uniform_affordable, False),
        reserve_random=shared(reserve_random, False),
        reserve_mean_greedy=shared(reserve_mean_policy(protocol["train_means"])),
        static_mixture=shared(static_mixture_policy(protocol["static_mixture_weights"]), False),
        dqn_text=(text, [dqn_policy(agent) for agent in load_agents(text_dir, protocol, device)], False),
        dqn_feedback=(feedback, [dqn_policy(agent) for agent in
                                load_agents(policy_dir / "feedback_dqn", protocol, device)], False),
        budgeted_linucb=(feedback, bandits, False),
    )
    oracle, oracle_trace = evaluate_oracle(env, feedback)
    oracle = audit_trace(oracle, oracle_trace, rows, env, oracle["correct"])
    oracle["matrix_visibility"] = 1.0
    results, traces = {}, {}
    scalar_fields = (*env.metric_keys, "budget_utilization", "unused_micro", "oracle_gap",
                     "observed_pairs", "coverage", "served_fraction")
    for name, (observations, policies, deterministic) in methods.items():
        traces[name] = {}
        seeds = []
        for seed, policy in zip(protocol["seeds"], policies, strict=True):
            stats, trace = env.replay(observations, policy, seed=seed)
            seeds.append(dict(seed=seed, **audit_trace(stats, trace, rows, env, oracle["correct"])))
            traces[name][str(seed)] = trace
        results[name] = dict({key: mean(seed[key] for seed in seeds) for key in scalar_fields},
                             seeds=seeds, deterministic=deterministic)
    ranking = sorted(results, key=lambda name: (-results[name]["correct"], results[name]["cost_micro"], name))
    summary = dict(models=list(MODELS), seeds=list(SEEDS), question_count=len(rows), budget_mode="cny",
                   methods=results, ranking=ranking, oracle_dp=oracle, **budget_fields(env))
    return summary, dict(methods=traces, oracle_dp=oracle_trace)


def write_results(out, summary, traces):
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    write_json(out / "evaluation_traces.json", traces)
    columns = ("rank", "method", "model", "correct", "accuracy", "served", "served_fraction", "cost_cny",
               "cost_micro", "unused_micro", "budget_utilization", "oracle_gap", "observed_pairs", "coverage")
    with (out / "ranking.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for rank, name in enumerate(summary["ranking"], 1):
            metrics = summary["methods"][name]
            model = MODELS[int(name.removeprefix("fixed_"))] if name.startswith("fixed_") else ""
            writer.writerow(dict(rank=rank, method=name, model=model,
                                 **{key: metrics[key] for key in columns[3:]}))
            print(f"{rank:2d} {name:20s} {metrics['correct']:.2f}/{summary['question_count']}", flush=True)
    print(f"Oracle DP (offline): {summary['oracle_dp']['correct']}/{summary['question_count']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validation", "test", "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="artifacts/replay")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    torch.set_num_threads(1)
    plan = read_plan()
    protocol = load_protocol(plan)
    splits = {"validation": "val", "test": "test"}
    partitions = {name: load_rows(split, plan) for name, split in splits.items() if args.stage in ("all", name)}
    no_overlap(*partitions.values())
    output = ROOT / args.output
    for name, rows in partitions.items():
        print(f"Replaying {name} ({args.device}).", flush=True)
        summary, traces = evaluate(protocol, rows, args.device)
        summary.update(split=name, dataset_sha256=plan["splits"][splits[name]]["sha256"],
                       protocol_sha256=digest(PROTOCOL), scope="Historical replay with frozen policies")
        write_results(output / name, summary, traces)


if __name__ == "__main__":
    main()
