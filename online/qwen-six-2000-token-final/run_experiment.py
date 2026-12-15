"""Replay the packaged six-model token-budget experiment."""

import argparse

import joblib
import torch

from budget_replay import TokenBudgetReplay, make_token_rows
from budgeted_bandit import load_budgeted_bandits
from dqn_agent import DQNAgent
from ledger import summarize, text_token_policy, with_evaluation_metrics
from oracle_dp import evaluate_oracle
from predictors import predict_from_model, with_predictions
from protocol import EPISODE_LENGTH, MODELS, ROOT, SEEDS, digest, load_plan, load_split, read_json
from reporting import write_report
from strategies import fixed_policy, reserve_mean_policy, reserve_random, static_mixture_policy, uniform_affordable


POLICIES = ROOT / "artifacts/policies"
PROTOCOL = ROOT / "protocol.json"


def load_protocol(plan):
    protocol = read_json(PROTOCOL)
    if (tuple(protocol["models"]) != MODELS or list(MODELS) != plan["model_order"]
            or tuple(protocol["seeds"]) != SEEDS or protocol["episode_length"] != EPISODE_LENGTH
            or protocol["budget_per_episode_tokens"] != 7500):
        raise ValueError("The six-model protocol differs from the packaged experiment.")
    for name, expected in protocol["policy_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen policy file differs from the archive: {name}")
    return protocol


def environment(protocol):
    return TokenBudgetReplay(protocol["budget_per_episode_tokens"], protocol["reference_tokens"],
                             protocol["output_token_reservations"], tuple(protocol["models"]))


def load_agents(directory, protocol, device):
    config_file = directory / "config.json"
    config = read_json(config_file)
    keys = ("models", "episode_length", "budget_per_episode_tokens", "reference_tokens", "output_token_reservations")
    if any(config[key] != protocol[key] for key in keys) or config["dqn_seeds"] != protocol["seeds"]:
        raise ValueError(f"Inconsistent model order, seed order, or budget in {directory.name}.")
    agents = []
    for seed in SEEDS:
        agent = DQNAgent(config, config_sha256=digest(config_file), seed=seed, device=device)
        metadata = agent.load(directory / f"seed{seed}.pt", config)
        if metadata["seed"] != seed:
            raise ValueError(f"Unexpected selected checkpoint in {directory.name}.")
        agents.append(agent)
    return agents


def make_dqn_policy(agent):
    def choose(obs, info, _rng):
        return agent.act(obs, info["action_mask"], epsilon=0)

    return choose


def evaluate(protocol, raw, device, output, split, export_sha):
    env = environment(protocol)
    rows = list(make_token_rows(raw, protocol["output_token_reservations"], env.models))
    feedback = with_predictions(rows, [(0.0,) * env.skip] * len(rows))
    predictor = joblib.load(POLICIES / "text_dqn/predictor.joblib")
    text = with_predictions(rows, predict_from_model(predictor, [row.question for row in rows]))
    bandits, bandit_report = load_budgeted_bandits(POLICIES / "linucb")
    if (bandit_report["model_order"] != protocol["models"]
            or bandit_report["budget_per_episode"] != env.budget
            or bandit_report["episode_length"] != env.episode_length
            or [record["seed"] for record in bandit_report["seeds"]] != protocol["seeds"]):
        raise ValueError("The saved LinUCB policy differs from the six-model experiment.")

    def shared(policy, observations=feedback, deterministic=True):
        return observations, [policy] * len(SEEDS), deterministic

    def dqn(name, observations):
        return observations, [make_dqn_policy(agent) for agent in load_agents(POLICIES / name, protocol, device)], False

    procedures = {f"fixed_{i}": shared(fixed_policy(i)) for i in range(env.skip)}
    procedures.update(
        uniform_affordable=shared(uniform_affordable, deterministic=False),
        reserve_random=shared(reserve_random, deterministic=False),
        reserve_mean_greedy=shared(reserve_mean_policy(protocol["train_means"])),
        static_mixture=shared(static_mixture_policy(protocol["static_mixture_weights"]), deterministic=False),
        text_token_rule=shared(text_token_policy(env.reference, protocol["text_penalty"]), text),
        dqn_text=dqn("text_dqn", text),
        dqn_feedback=dqn("feedback_dqn", feedback),
        budgeted_linucb=(feedback, bandits, False),
    )
    oracle, oracle_trace = evaluate_oracle(env, feedback)
    oracle = with_evaluation_metrics(oracle, oracle_trace, env, len(rows), oracle["correct"])
    oracle["matrix_visibility"] = 1.0
    replays = {name: ([env.replay(observations, policy, seed=seed)
                       for seed, policy in zip(SEEDS, policies, strict=True)], deterministic)
               for name, (observations, policies, deterministic) in procedures.items()}
    methods, traces = summarize(replays, env, protocol, len(rows), oracle["correct"])
    return write_report(output, protocol, split, rows, methods, traces, oracle, oracle_trace,
                        scope="Historical test or validation replay with archived six-model policies",
                        dataset_sha256=export_sha, protocol_sha256=digest(PROTOCOL))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validation", "test", "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="artifacts/replay")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    torch.set_num_threads(1)
    plan = load_plan()
    protocol = load_protocol(plan)
    for stage, split in (("validation", "val"), ("test", "test")):
        if args.stage in ("all", stage):
            records, export_sha = load_split(split, plan, frozen_sha256=protocol["source_freeze_sha256"])
            expected = (protocol["test_export_sha256"] if split == "test"
                        else protocol["development_exports_sha256"][split])
            if export_sha != expected:
                raise ValueError(f"Scored question records changed: {split}.")
            evaluate(protocol, records, args.device, ROOT / args.output / stage, stage, export_sha)


if __name__ == "__main__":
    main()
