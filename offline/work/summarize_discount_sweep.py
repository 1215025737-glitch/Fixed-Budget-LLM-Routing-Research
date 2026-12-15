"""Replay selected checkpoints and compare discounts on paired validation episodes."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import random
from statistics import mean, stdev
import sys

from run_discount_sweep import BUDGETS, GAMMAS, SEEDS
from train_and_compare_two_budgets import digest, evaluate_dqn_10d, read, write_csv, write_json


def verify_run(folder, budget, gamma, seed, base, val, manifest, provenance):
    import torch
    from src.dqn_agent import DQNAgent

    config_path = folder / "config.json"
    checkpoint = folder / "best.pt"
    config = read(config_path)
    run = read(folder / "run.json")
    assert run["seed"] == seed and not run["test_data_read"]
    manifest_hash = run.get("validation_manifest_sha256", run.get("validation_episode_manifest_sha256"))
    assert manifest_hash == provenance["validation_episode_manifest_sha256"]
    assert run["torch_version"] == str(torch.__version__) and run["torch_threads"] == torch.get_num_threads()
    assert (config["budget"], config["state_dim"]) == (budget, 10)
    for key in ("state_version", "models", "costs", "action_dim", "episode_length"):
        assert config[key] == base[key]
    assert config["dqn"] == {**base["dqn"], "gamma": gamma}
    assert config["action_constraint"] == "reserve_minimum_cost_for_remaining_requests"
    assert (run["episodes"], run["env_steps"], run["gradient_steps"]) == (500, 50_000, 49_000)
    config_hash = digest(config_path.read_bytes())
    checkpoint_hash = digest(checkpoint.read_bytes())
    assert config_hash == run["config_sha256"] and checkpoint_hash == run["checkpoint_sha256"]

    history = [json.loads(line) for line in (folder / "validation.jsonl").read_bytes().splitlines()]
    assert [row["episode"] for row in history] == list(range(25, 501, 25))
    best = max(history, key=lambda row: (row["mean_reward_per_request"], -row["mean_spent_cost"], -row["episode"]))
    stored = run["best"] if "best" in run else run["best_development_validation"]
    assert best["selected"] and all(best[key] == value for key, value in stored.items())
    expected = [{
        "episode_id": row["episode_id"],
        "correct": row.get("correct", row.get("total_reward")),
        "cost": row.get("cost", row.get("spent_cost")),
        "coverage": row["coverage"],
    } for row in best["episode_results"]]
    agent = DQNAgent(config, config_sha256=config_hash, seed=seed, device="cpu")
    agent.load(checkpoint, config)
    replayed = evaluate_dqn_10d(agent, config, val, manifest, val.predictions_by_id)
    assert replayed == expected and len(expected) == 20
    assert all(0 <= row["cost"] <= budget and row["coverage"] == 1 for row in replayed)
    assert mean(row["correct"] for row in replayed) / 100 == best["mean_reward_per_request"]
    seed_row = {
        "budget": budget, "gamma": gamma, "seed": seed, "best_episode": best["episode"],
        "validation_score": best["mean_reward_per_request"], "mean_cost": best["mean_spent_cost"],
        "coverage": best["mean_coverage"], "episode_500_score": history[-1]["mean_reward_per_request"],
        "reused_gamma_1_run": gamma == 1, "checkpoint_sha256": checkpoint_hash,
    }
    return seed_row, replayed


def summarize(seed_rows, episodes):
    rng = random.Random(20261206)
    results = []
    for budget, gamma in product(BUDGETS, (*GAMMAS, 1.0)):
        seeds = [row for row in seed_rows if row["budget"] == budget and row["gamma"] == gamma]
        reference = [row for row in seed_rows if row["budget"] == budget and row["gamma"] == 0]
        score_deltas = [(row["validation_score"] - control["validation_score"]) * 100
                        for row, control in zip(seeds, reference, strict=True)]
        by_episode = defaultdict(list)
        for seed in SEEDS:
            current, immediate = episodes[budget, gamma, seed], episodes[budget, 0.0, seed]
            for row, control in zip(current, immediate, strict=True):
                assert row["episode_id"] == control["episode_id"]
                by_episode[row["episode_id"]].append(row["correct"] - control["correct"])
        delta_pp = [mean(deltas) for deltas in by_episode.values()]
        assert abs(mean(delta_pp) - mean(score_deltas)) < 1e-12
        sampled = sorted(mean(rng.choices(delta_pp, k=len(delta_pp))) for _ in range(10_000))
        results.append({
            "budget": budget, "gamma": gamma,
            "validation_score": mean(row["validation_score"] for row in seeds),
            "seed_std": stdev(row["validation_score"] for row in seeds),
            "episode_500_mean_score": mean(row["episode_500_score"] for row in seeds),
            "mean_cost": mean(row["mean_cost"] for row in seeds),
            "coverage": mean(row["coverage"] for row in seeds),
            "delta_vs_gamma_0_pp": mean(delta_pp),
            "paired_episode_bootstrap_95_low_pp": sampled[250],
            "paired_episode_bootstrap_95_high_pp": sampled[9749],
            "seed_0_delta_pp": score_deltas[0], "seed_1_delta_pp": score_deltas[1],
            "seed_2_delta_pp": score_deltas[2],
            "episode_wins": sum(delta > 0 for delta in delta_pp),
            "episode_ties": sum(delta == 0 for delta in delta_pp),
            "episode_losses": sum(delta < 0 for delta in delta_pp),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive, output = args.archive.resolve(), args.output.resolve()
    runtime = archive / "input_bundle" / "runtime"
    tuned = archive / "text_routing_tuned_test"
    sys.path[:0] = [str(runtime), str(tuned)]

    import torch
    from src.text_prediction_inputs import load_delivery

    torch.set_num_threads(1)
    base, _, val, manifest, provenance = load_delivery(runtime, archive / "input_bundle" / "delivery")
    previous_budgets = output.parent / "200_400预算_DQN重训与17策略比较" / "training_runs"
    previous_300 = output.parent / "十维DQN_18套同环境网格" / "runs" / "c00"
    seed_rows, episodes = [], {}
    for budget, gamma, seed in product(BUDGETS, (*GAMMAS, 1.0), SEEDS):
        if gamma != 1:
            folder = output / "training_runs" / f"budget_{budget}_gamma_{gamma:.2f}_seed_{seed}"
        elif budget == 300:
            folder = previous_300 / f"seed_{seed}"
        else:
            folder = previous_budgets / f"budget_{budget}_10d_seed_{seed}"
        validated, replayed = verify_run(folder, budget, gamma, seed, base, val, manifest, provenance)
        seed_rows.append(validated)
        episodes[budget, gamma, seed] = replayed

    result = summarize(seed_rows, episodes)
    write_csv(output / "discount_comparison.csv", result)
    write_csv(output / "seed_checkpoints.csv", seed_rows)
    write_csv(output / "validation_episodes.csv", [
        {"budget": budget, "gamma": gamma, "seed": seed, **row}
        for (budget, gamma, seed), group in episodes.items() for row in group
    ])
    write_json(output / "summary.json", {
        "scope": "ten-feature reserve DQN, existing validation, greedy actions",
        "metric": "undiscounted total correct / 100 arriving questions",
        "budgets": BUDGETS, "gamma_values": (*GAMMAS, 1.0), "seeds": SEEDS,
        "new_runs": 27, "reused_gamma_1_runs": 9, "training_episodes_per_run": 500,
        "checkpoint_selection": "every 25 episodes, highest validation score, lower cost, earlier episode",
        "validation_manifest_sha256": provenance["validation_episode_manifest_sha256"],
        "training_predictions_sha256": provenance["train"]["prediction_sha256"],
        "validation_predictions_sha256": provenance["val"]["prediction_sha256"],
        "test_data_read": False,
        "paired_intervals": "descriptive, resample the 20 validation episodes after averaging three seeds",
        "results": result,
    })
    for row in result:
        print(f"budget={row['budget']} gamma={row['gamma']:.2f} "
              f"score={row['validation_score']:.3%} cost={row['mean_cost']:.2f} "
              f"vs gamma=0: {row['delta_vs_gamma_0_pp']:+.3f} pp")


if __name__ == "__main__":
    main()
