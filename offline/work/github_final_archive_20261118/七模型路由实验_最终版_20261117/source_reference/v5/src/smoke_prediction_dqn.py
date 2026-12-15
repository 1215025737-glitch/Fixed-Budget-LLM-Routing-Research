"""Run a 30-episode development smoke test with A's pilot predictions."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.multi_model_env import make_policy_info
from src.prediction_routing_env import PredictionRoutingEnv
from src.text_prediction_inputs import load_delivery
from tools.protocol_lib import digest


def environment(config, rows, predictions):
    return PredictionRoutingEnv(
        rows, config["models"], config["costs"], config["budget"], predictions
    )


def validate_smoke(agent, val, manifest):
    results = []
    for episode in manifest["episodes"]:
        rows = [val.records_by_id[sample_id] for sample_id in episode["sample_ids"]]
        env = environment(agent.config, rows, val.predictions_by_id)
        obs, info = env.reset()
        while not env.done:
            policy_info = make_policy_info(info)
            action = agent.act(obs, policy_info["action_mask"], epsilon=0.0)
            obs, _, _, _, info = env.step(action)
        answered = sum(step["model_id"] is not None for step in env.ledger)
        results.append({
            "episode_id": episode["episode_id"], "total_reward": info["total_reward"],
            "spent_cost": sum(step["cost"] for step in env.ledger),
            "coverage": answered / len(rows),
        })
    return {
        "mean_reward_per_request": mean(row["total_reward"] for row in results) / agent.config["episode_length"],
        "mean_spent_cost": mean(row["spent_cost"] for row in results),
        "mean_coverage": mean(row["coverage"] for row in results),
        "episode_results": results,
    }


def smoke(config, train, val, manifest, provenance, output):
    import torch
    from src.dqn_agent import DQNAgent
    from src.train_dqn import train_episode, write_jsonl

    torch.set_num_threads(1)
    seed = config["train_seeds"][0]
    config_bytes = (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode()
    config_sha = digest(config_bytes)
    agent = DQNAgent(config, config_sha256=config_sha, seed=seed, device="cpu")
    rng = random.Random(f"dqn-training-episodes:{seed}")
    train_rows = list(train.records_by_id.values())
    settings = config["dqn"]
    count = settings["smoke_episodes"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_bytes(config_bytes)
    checkpoint = output / "best.pt"
    best_rank, best, best_q = None, None, None
    probe_obs = (1.0, 1.0, 0.5) + (0.5,) * 7

    with (
        (output / "train.jsonl").open("w", encoding="utf-8") as train_log,
        (output / "loss.jsonl").open("w", encoding="utf-8") as loss_log,
        (output / "validation.jsonl").open("w", encoding="utf-8") as val_log,
    ):
        for episode in range(1, count + 1):
            rows = rng.sample(train_rows, config["episode_length"])
            env = environment(config, rows, train.predictions_by_id)
            row = train_episode(agent, env, loss_log)
            write_jsonl(train_log, {"episode": episode, **row})
            if episode % settings["validate_every_episodes"] != 0 and episode != count:
                continue
            validation = validate_smoke(agent, val, manifest)
            rank = (validation["mean_reward_per_request"], -validation["mean_spent_cost"], -agent.env_steps)
            selected = best_rank is None or rank > best_rank
            scores = {key: value for key, value in validation.items() if key != "episode_results"}
            if selected:
                best_rank, best = rank, {"episode": episode, **scores}
                agent.save(checkpoint, {"status": config["status"], "validation": best})
                best_q = agent.q_values(probe_obs)
            write_jsonl(val_log, {"episode": episode, "selected": selected, **validation})
            print(f"Development validation {episode}/{count}: {scores['mean_reward_per_request']:.4f}", flush=True)

    restored = DQNAgent(config, config_sha256=config_sha, seed=seed, device="cpu")
    restored.load(checkpoint, config)
    torch.testing.assert_close(restored.q_values(probe_obs), best_q, rtol=0, atol=0)
    run = {
        **provenance,
        "config_sha256": config_sha, "checkpoint_sha256": digest(checkpoint.read_bytes()),
        "seed": seed, "device": "cpu", "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__), "state_dim": config["state_dim"],
        "action_dim": config["action_dim"],
        "episodes": count, "env_steps": agent.env_steps, "gradient_steps": agent.gradient_steps,
        "best_development_validation": best, "cpu_reload_same_q_values": True,
    }
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only and args.output is None:
        parser.error("--output is required for the development smoke test")
    try:
        config, train, val, manifest, provenance = load_delivery(ROOT, args.delivery)
        if args.check_only:
            print(json.dumps(provenance, indent=2))
        else:
            smoke(config, train, val, manifest, provenance, args.output)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Development smoke failed: {exc}\n")


if __name__ == "__main__":
    main()
