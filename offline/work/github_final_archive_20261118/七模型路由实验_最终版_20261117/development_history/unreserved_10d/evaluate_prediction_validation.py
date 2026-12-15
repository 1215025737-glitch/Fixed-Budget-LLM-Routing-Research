"""Compare the original and text-routing methods on the fixed validation list."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

RANDOM_METHODS = {"uniform_affordable", "reserve_random", "static_mixture"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def ranked(record):
    return (record["mean_reward_per_request"], -record["mean_spent_cost"], -record["episode"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True, help="Repository containing v5 checkpoints")
    parser.add_argument("--runs", type=Path, required=True, help="Folder with ten-feature DQN seed runs")
    parser.add_argument("--output", type=Path, required=True, help="New validation output directory")
    args = parser.parse_args()

    sys.path.insert(0, str(args.package.resolve()))
    from run_same_machine import ROOT, dump, read, sha, verify_package
    from src.baselines_multi import load_training_means, make_policy
    from src.dqn_agent import DQNAgent, GreedyDQNPolicy
    from src.evaluate_multi import EPISODE_SEED_STRIDE
    from src.multi_model_env import make_policy_info
    from src.smoke_prediction_dqn import environment
    from src.text_prediction_inputs import load_delivery
    import torch

    reference = ROOT / "复习依据"
    sys.path.insert(0, str(reference))
    from predicted_policy_reference import PredictedReserveRule

    torch.set_num_threads(1)
    verify_package()
    proposal_config, _, val, manifest, input_provenance = load_delivery(ROOT / "runtime", ROOT / "delivery")
    base = read(ROOT / "runtime/config_frozen.json")
    plan = read(args.repo / "artifacts/final_run_plan.json")
    base_hash = input_provenance["base_config_sha256"]
    val_hash = input_provenance["validation_episode_manifest_sha256"]
    assert plan["config_sha256"] == base_hash
    assert plan["protocol_manifest_sha256"] == input_provenance["base_protocol_sha256"]

    training_means_file = "artifacts/protocol/training_means.json"
    mixture_file = plan["mixture_weights_path"]
    for path in (training_means_file, mixture_file):
        assert sha(args.repo / path) == plan["frozen_file_hashes"][path], path
    means = load_training_means(args.repo / training_means_file, base["models"])
    mixture = read(args.repo / mixture_file)
    assert mixture["manifest_sha256"] == val_hash
    assert mixture["config_sha256"] == base_hash
    assert mixture["policy_seeds"] == base["train_seeds"]
    assert mixture["models"] == base["models"] and mixture["costs"] == base["costs"]
    rules = read(reference / "selected_rules.json")
    assert rules["models"] == base["models"] and rules["costs"] == base["costs"]
    assert rules["state_order"] == proposal_config["state_features"]
    assert rules["static_mixture_probabilities"] == mixture["probabilities"]
    cost_penalty = rules["selected_lambda"]["text_reserve_rule"]
    assert cost_penalty in rules["rule"]["lambda_candidates"]

    # Entries contain the callable policy, its input dimension and per-run provenance.
    entries = []
    for method in base["required_baselines"]:
        policy = make_policy(method, base, training_means=means, probabilities=mixture["probabilities"])
        for policy_seed in mixture["policy_seeds"] if method in RANDOM_METHODS else [None]:
            entries.append((policy, 3, {
                "method": method, "policy_seed": policy_seed, "training_seed": None,
                "config_sha256": base_hash, "checkpoint_sha256": None,
            }))

    previous = read(args.repo / "artifacts/stage6/selected_checkpoints.json")
    assert previous["manifest_sha256"] == val_hash
    old_selection = {row["training_seed"]: row for row in previous["checkpoints"]}
    new_selection, training_checks = {}, []

    for item in plan["checkpoints"]:
        seed = item["training_seed"]
        checkpoint = args.repo / item["path"]
        checkpoint_hash = sha(checkpoint)
        assert item["sha256"] == old_selection[seed]["sha256"] == checkpoint_hash
        agent = DQNAgent(base, config_sha256=base_hash, seed=seed, device="cpu")
        agent.load(checkpoint, base)
        entries.append((GreedyDQNPolicy(agent), 3, {
            "method": "dqn_v1", "policy_seed": None, "training_seed": seed,
            "config_sha256": base_hash, "checkpoint_sha256": checkpoint_hash,
        }))
    assert sorted(old_selection) == proposal_config["train_seeds"]

    entries.append((PredictedReserveRule(base["costs"], cost_penalty), 10, {
        "method": "predicted_reserve_rule", "policy_seed": None, "training_seed": None,
        "config_sha256": input_provenance["extension_proposal_sha256"], "checkpoint_sha256": None,
        "rule_config_sha256": sha(reference / "selected_rules.json"), "lambda": cost_penalty,
    }))

    for seed in proposal_config["train_seeds"]:
        folder = args.runs / f"seed_{seed}"
        config = read(folder / "config.json")
        run = read(folder / "run.json")
        checkpoint = folder / "best.pt"
        checkpoint_hash = sha(checkpoint)
        config_hash = sha(folder / "config.json")
        assert run["seed"] == seed and run["device"] == "cpu" and run["torch_threads"] == 1
        assert run["config_sha256"] == config_hash and run["checkpoint_sha256"] == checkpoint_hash
        assert not run["test_data_read"] and run["checkpoint_reload_matches_all_validation_episodes"]
        assert config["dqn"] == proposal_config["dqn"] and config["state_features"] == proposal_config["state_features"]
        assert all(run[key] == value for key, value in input_provenance.items() if key != "status")
        target_episodes = config["dqn"]["formal_episodes_per_seed"]
        interval = config["dqn"]["validate_every_episodes"]
        updates = target_episodes * config["episode_length"] - config["dqn"]["warmup_env_steps"]
        assert (run["episodes"], run["env_steps"], run["gradient_steps"]) == (target_episodes, 50_000, updates)
        train_log = read_jsonl(folder / "train.jsonl")
        losses = read_jsonl(folder / "loss.jsonl")
        validations = read_jsonl(folder / "validation.jsonl")
        assert [row["episode"] for row in train_log] == list(range(1, target_episodes + 1))
        assert len(losses) == updates and all(
            row["gradient_step"] == i and math.isfinite(row["loss"]) for i, row in enumerate(losses, 1)
        )
        assert all(row["spent_cost"] + row["remaining_budget"] == base["budget"]
                   and row["remaining_budget"] >= 0 for row in train_log)
        assert [row["episode"] for row in validations] == list(range(interval, target_episodes + 1, interval))
        best = max(validations, key=ranked)
        assert best["selected"] and {k: best[k] for k in run["best_development_validation"]} == (
            run["best_development_validation"]
        )
        new_selection[seed] = best
        training_checks.append({
            "training_seed": seed, "train_episodes": len(train_log), "finite_updates": len(losses),
            "validation_checks": len(validations), **run["best_development_validation"],
            "elapsed_seconds": run["wall_seconds_including_validation"],
            "checkpoint_sha256": checkpoint_hash,
        })
        agent = DQNAgent(config, config_sha256=config_hash, seed=seed, device="cpu")
        agent.load(checkpoint, config)
        entries.append((GreedyDQNPolicy(agent), 10, {
            "method": "dqn_pred7_v1", "policy_seed": None, "training_seed": seed,
            "config_sha256": config_hash, "checkpoint_sha256": checkpoint_hash,
        }))

    assert len(entries) == 24
    args.output.mkdir(parents=True, exist_ok=False)
    rows, per_run = [], []
    with (args.output / "steps.jsonl").open("x", encoding="utf-8") as steps:
        for run_index, (policy, dim, meta) in enumerate(entries):
            run_id = f"run_{run_index:02d}"
            run_rows = []
            for index, ep in enumerate(manifest["episodes"]):
                records = [val.records_by_id[sid] for sid in ep["sample_ids"]]
                env = environment(proposal_config, records, val.predictions_by_id)
                policy.reset((meta["policy_seed"] or 0) * EPISODE_SEED_STRIDE + index)
                obs, info = env.reset()
                action_counts = Counter()
                for position in range(len(records)):
                    observation = obs[:dim]
                    public = make_policy_info(info)
                    action = policy.act(observation, public)
                    assert type(action) is int and 0 <= action < base["action_dim"] and public["action_mask"][action]
                    obs, _, done, truncated, info = env.step(action)
                    assert done == (position == len(records) - 1) and not truncated
                    action_counts[action] += 1
                    step = {"run_id": run_id, "episode_id": ep["episode_id"], "observation": observation,
                            **env.ledger[-1]}
                    steps.write(json.dumps(step, ensure_ascii=False, allow_nan=False) + "\n")
                cost = sum(step["cost"] for step in env.ledger)
                assert cost + info["remaining_budget"] == base["budget"] and info["remaining_budget"] >= 0
                answered = len(records) - action_counts[base["skip_action"]]
                run_rows.append({
                    "run_id": run_id, "method": meta["method"], "training_seed": meta["training_seed"],
                    "policy_seed": meta["policy_seed"], "episode_id": ep["episode_id"],
                    "request_count": len(records), "total_reward": info["total_reward"],
                    "reward_per_request": info["total_reward"] / len(records), "spent_cost": cost,
                    "coverage": answered / len(records), "answered_count": answered,
                    **{f"action_{i}_count": action_counts[i] for i in range(base["action_dim"])},
                })
            rows.extend(run_rows)
            per_run.append({
                "run_id": run_id, **meta,
                "state_version": proposal_config["state_version"] if dim == 10 else base["state_version"],
                "predictor_manifest_sha256": input_provenance["val"]["manifest_sha256"] if dim == 10 else None,
                "prediction_sha256": input_provenance["val"]["prediction_sha256"] if dim == 10 else None,
                "mean_reward_per_request": mean(row["total_reward"] for row in run_rows) / base["episode_length"],
                "mean_spent_cost": mean(row["spent_cost"] for row in run_rows),
                "coverage": mean(row["coverage"] for row in run_rows),
            })

    assert len(rows) == 480 and sum(row["request_count"] for row in rows) == 48_000
    assert len({(row["run_id"], row["episode_id"]) for row in rows}) == len(rows)
    by_method = defaultdict(list)
    for item in per_run:
        method, seed = item["method"], item["training_seed"]
        by_method[method].append(item)
        if method == "dqn_v1":
            assert item["mean_reward_per_request"] == old_selection[seed]["mean_reward_per_request"]
        if method == "dqn_pred7_v1":
            expected = new_selection[seed]["episode_results"]
            actual = [row for row in rows if row["run_id"] == item["run_id"]]
            assert [{k: row[k] for k in expected[0]} for row in actual] == expected
    methods = []
    for method, runs in by_method.items():
        values = [run["mean_reward_per_request"] for run in runs]
        methods.append({
            "method": method, "runs": len(runs), "mean_reward_per_request": mean(values),
            "reward_std_across_seeds": stdev(values) if len(values) > 1 else None,
            "mean_spent_cost": mean(run["mean_spent_cost"] for run in runs),
            "coverage": mean(run["coverage"] for run in runs),
        })
    methods.sort(key=lambda row: -row["mean_reward_per_request"])
    metrics = {row["method"]: row for row in methods}
    reference_rows = read(reference / "validation_summary.json")["summary"]
    recorded = {row["method"]: row for row in reference_rows}
    for method, reference_method in (
        ("static_mixture", "static_mixture"), ("predicted_reserve_rule", "text_reserve_rule"),
    ):
        assert math.isclose(metrics[method]["mean_reward_per_request"],
                            recorded[reference_method]["mean_reward_per_request"], abs_tol=1e-12)
        assert math.isclose(metrics[method]["mean_spent_cost"],
                            recorded[reference_method]["mean_spent_cost"], abs_tol=1e-12)
        assert metrics[method]["coverage"] == recorded[reference_method]["coverage"]

    for filename, data in (("episodes.csv", rows), ("methods.csv", methods)):
        with (args.output / filename).open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    report = {
        "status": "DEVELOPMENT_VALIDATION_ONLY", "prediction_input": input_provenance,
        "evaluation_device": "cpu", "test_data_read": False, "methods": methods,
        "runs": per_run, "training_checks": training_checks,
        "episodes": len(rows), "steps": 48_000,
        "length_rule_reference_from_A": recorded["length_reserve_rule"],
        "length_rule_reference_sha256": sha(reference / "validation_summary.json"),
    }
    dump(args.output / "run.json", report)
    print(json.dumps({"training_checks": training_checks, "methods": methods}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

