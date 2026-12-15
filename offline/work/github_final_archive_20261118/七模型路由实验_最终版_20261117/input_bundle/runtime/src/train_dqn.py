"""Train masked DQN using only train.jsonl and select checkpoints on validation."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.dqn_agent import DQNAgent, GreedyDQNPolicy
from src.evaluate_multi import DEFAULT_CONFIG, DEFAULT_PROTOCOL, evaluate_policy, load_validation_inputs
from src.multi_model_env import MultiModelBudgetEnv
from tools.protocol_lib import digest, load_json


def load_training_records(protocol_path):
    data = (ROOT / "data" / "train.jsonl").read_bytes()
    if digest(data) != load_json(protocol_path)["source_sha256"]["train"]:
        raise ValueError("Training data SHA-256 differs from the frozen protocol")
    return [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]


def write_jsonl(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + "\n")


def train_episode(agent, env, loss_log):
    obs, info = env.reset()
    initial_epsilon = agent.epsilon()
    initial_gradient_step = agent.gradient_steps
    losses = []
    while not env.done:
        action = agent.act(obs, info["action_mask"], agent.epsilon())
        next_obs, reward, done, _, next_info = env.step(action)
        agent.store(obs, action, reward, next_obs, done, next_info["action_mask"])
        metrics = agent.learn()
        if metrics:
            losses.append(metrics["loss"])
            write_jsonl(loss_log, {"env_step": agent.env_steps, **metrics})
        obs, info = next_obs, next_info

    spent = sum(step["cost"] for step in env.ledger)
    if spent != agent.config["budget"] - info["remaining_budget"] or info["remaining_budget"] < 0:
        raise RuntimeError("Training episode budget and ledger do not reconcile")
    answered = sum(step["model_id"] is not None for step in env.ledger)
    return {
        "requests": len(env.ledger),
        "env_steps": agent.env_steps,
        "gradient_steps": agent.gradient_steps,
        "updates": agent.gradient_steps - initial_gradient_step,
        "replay_size": len(agent.replay),
        "epsilon_start": initial_epsilon,
        "epsilon_after": agent.epsilon(),
        "mean_loss": mean(losses) if losses else None,
        "total_reward": info["total_reward"],
        "spent_cost": spent,
        "remaining_budget": info["remaining_budget"],
        "answered_count": answered,
        "skip_count": len(env.ledger) - answered,
    }


def evaluate_validation(agent, records, manifest):
    return evaluate_policy(
        records, manifest, agent.config, GreedyDQNPolicy(agent),
        policy_seed=None, output_dir=None, method_name="dqn", training_seed=agent.seed,
    )


def run_training(config_path, output, *, seed, smoke, device):
    start_time = perf_counter()
    records, manifest, config = load_validation_inputs(config_path)
    if seed not in config["train_seeds"]:
        raise ValueError(f"Seed {seed} is outside the frozen training seed list")
    protocol_path = DEFAULT_PROTOCOL / "protocol_manifest.json"
    training = load_training_records(protocol_path)
    if len(training) < config["episode_length"]:
        raise ValueError("Training split does not contain enough requests for one episode")
    config_sha = digest(Path(config_path).read_bytes())
    if config_sha != load_json(protocol_path)["config_sha256"]:
        raise ValueError("Training configuration differs from the frozen protocol")

    dqn = config["dqn"]
    count = dqn["smoke_episodes"] if smoke else dqn["formal_episodes_per_seed"]
    agent = DQNAgent(config, config_sha256=config_sha, seed=seed, device=device)
    episode_rng = random.Random(f"dqn-training-episodes:{seed}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "best.pt"
    best_rank = None
    best_summary = None
    best_probe = None
    probe_obs = (1.0, 1.0, 0.5)

    with (
        (output / "train.jsonl").open("w", encoding="utf-8") as train_log,
        (output / "loss.jsonl").open("w", encoding="utf-8") as loss_log,
        (output / "validation.jsonl").open("w", encoding="utf-8") as val_log,
    ):
        for episode in range(1, count + 1):
            rows = episode_rng.sample(training, config["episode_length"])
            env = MultiModelBudgetEnv(rows, config["models"], config["costs"], config["budget"])
            train_row = train_episode(agent, env, loss_log)
            write_jsonl(train_log, {"episode": episode, **train_row})
            train_log.flush()
            loss_log.flush()

            if episode % dqn["validate_every_episodes"] != 0 and episode != count:
                continue
            validation = evaluate_validation(agent, records, manifest)
            score = mean(row["total_reward"] for row in validation)
            cost = mean(row["spent_cost"] for row in validation)
            rank = (score, -cost, -agent.env_steps)
            selected = best_rank is None or rank > best_rank
            summary = {
                "episode": episode,
                "env_steps": agent.env_steps,
                "gradient_steps": agent.gradient_steps,
                "mean_total_reward": score,
                "mean_reward_per_request": mean(row["reward_per_request"] for row in validation),
                "mean_spent_cost": cost,
                "mean_coverage": mean(row["coverage"] for row in validation),
            }
            if selected:
                agent.save(checkpoint, {"validation": summary})
                best_rank, best_summary = rank, summary
                best_probe = agent.q_values(probe_obs).cpu()
            write_jsonl(val_log, {**summary, "selected": selected, "episode_results": validation})
            val_log.flush()
            print(
                f"Episode {episode}/{count}: validation reward={score:.2f}, "
                f"cost={cost:.2f}, updates={agent.gradient_steps}",
                flush=True,
            )

    # Reopen using CPU map_location and check inference against the saved weights.
    restored = DQNAgent(config, config_sha256=config_sha, seed=seed, device="cpu")
    metadata = restored.load(checkpoint, config)
    if metadata["validation"] != best_summary:
        raise RuntimeError("Checkpoint validation metadata did not round-trip")
    torch.testing.assert_close(restored.q_values(probe_obs), best_probe, rtol=1e-5, atol=1e-6)
    run = {
        "mode": "smoke" if smoke else "formal",
        "training_seed": seed,
        "episodes": count,
        "env_steps": agent.env_steps,
        "gradient_steps": agent.gradient_steps,
        "replay_size": len(agent.replay),
        "epsilon_after": agent.epsilon(),
        "device": str(agent.device),
        "device_name": torch.cuda.get_device_name(agent.device) if agent.device.type == "cuda" else "CPU",
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "training_split": "train",
        "validation_split": "val",
        "validation_epsilon": 0.0,
        "config_sha256": config_sha,
        "protocol_sha256": digest(protocol_path.read_bytes()),
        "manifest_sha256": digest((DEFAULT_PROTOCOL / "val_episodes.json").read_bytes()),
        "best": best_summary,
        "checkpoint_sha256": digest(checkpoint.read_bytes()),
        "cpu_checkpoint_reload_verified": True,
        "elapsed_seconds": perf_counter() - start_time,
    }
    (output / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu")
    torch.set_num_threads(1)
    mode = "smoke" if args.smoke else "formal"
    output = args.output or ROOT / "logs" / "dqn" / f"{mode}_seed_{args.seed}"
    print(f"DQN {mode} on {device}, seed {args.seed}", flush=True)
    try:
        run = run_training(args.config, output, seed=args.seed, smoke=args.smoke, device=device)
    except (ValueError, OSError, KeyError, FloatingPointError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")
    print(f"Checkpoint: {output / 'best.pt'}")
    print(f"Completed {run['env_steps']} environment steps and {run['gradient_steps']} updates")


if __name__ == "__main__":
    main()
