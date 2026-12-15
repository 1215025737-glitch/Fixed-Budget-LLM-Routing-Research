"""Train one reserve-constrained ten-feature DQN seed on pilot features."""
import argparse
import json
from pathlib import Path
import random
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="A's same-machine assessment package")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this seed")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    start = perf_counter()

    sys.path.insert(0, str(args.package.resolve()))
    from run_same_machine import ROOT, collect_environment, read, sha, verify_package
    from src.dqn_agent import DQNAgent
    from reserve_prediction_env import ReservePredictionRoutingEnv, validate_reserve
    from src.text_prediction_inputs import load_delivery
    from src.train_dqn import train_episode, write_jsonl
    import torch

    torch.set_num_threads(1)
    verify_package()
    config, train, val, manifest, provenance = load_delivery(ROOT / "runtime", ROOT / "delivery")
    if args.seed not in config["train_seeds"]:
        parser.error(f"--seed must be one of {config['train_seeds']}")
    config.update(
        status="DEVELOPMENT_PILOT_VALIDATION",
        version="text-routing-pilot-reserve-500-v1",
        scope="three_seed_reserve_development_validation",
        action_constraint="reserve_minimum_cost_for_remaining_requests",
        notes=["Uses the pilot prediction delivery. Selection and evaluation use the validation split."],
    )
    search = read(Path(__file__).with_name("search_plan.json"))
    candidate = next(item for item in search["candidates"] if item["id"] == args.candidate)
    if candidate["id"] == "c00":
        raise ValueError("c00 reuses the original reserve runs")
    family = candidate["family"]
    config.update(version="reserve-validation-tuning-v1", scope="validation_tuning", feature_family=family)
    config["dqn"].update(learning_rate=candidate["lr"], epsilon_decay_env_steps=candidate["decay"])
    if family != "text":
        from feature_input import apply_feature_family
        for name, split in (("train", train), ("val", val)):
            split.predictions_by_id = apply_feature_family(
                family, split.predictions_by_id, read(Path(__file__).parent / "features" / f"{name}_length.json")
            )
    settings = config["dqn"]
    episodes = settings["formal_episodes_per_seed"]
    interval = settings["validate_every_episodes"]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "config.json"
    config_path.write_bytes((json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    config_sha = sha(config_path)
    agent = DQNAgent(config, config_sha256=config_sha, seed=args.seed, device="cpu")
    rng = random.Random(f"dqn-training-episodes:{args.seed}")
    train_rows = list(train.records_by_id.values())
    checkpoint = output / "best.pt"

    best_rank = None
    best = None
    with (
        (output / "train.jsonl").open("x", encoding="utf-8") as train_log,
        (output / "loss.jsonl").open("x", encoding="utf-8") as loss_log,
        (output / "validation.jsonl").open("x", encoding="utf-8") as val_log,
    ):
        for episode in range(1, episodes + 1):
            rows = rng.sample(train_rows, config["episode_length"])
            env = ReservePredictionRoutingEnv(config, rows, train.predictions_by_id)
            metrics = train_episode(agent, env, loss_log)
            write_jsonl(train_log, {"episode": episode, **metrics})
            if episode % interval != 0 and episode != episodes:
                continue

            validation = validate_reserve(agent, val, manifest)
            rank = (validation["mean_reward_per_request"], -validation["mean_spent_cost"], -episode)
            selected = best_rank is None or rank > best_rank
            if selected:
                best_rank = rank
                best = {"episode": episode, **validation}
                summary = {k: v for k, v in best.items() if k != "episode_results"}
                agent.save(checkpoint, {"status": config["status"], "validation": summary})
            write_jsonl(val_log, {"episode": episode, "selected": selected, **validation})
            print(f"seed {args.seed} | {episode:3d}/{episodes} | validation {rank[0]:.4f} | "
                  f"best {best_rank[0]:.4f}", flush=True)

    restored = DQNAgent(config, config_sha256=config_sha, seed=args.seed, device="cpu")
    restored.load(checkpoint, config)
    reloaded = validate_reserve(restored, val, manifest)
    if reloaded != {k: v for k, v in best.items() if k != "episode"}:
        raise RuntimeError("The checkpoint did not reproduce its selection validation results")
    run = {
        **provenance,
        "status": config["status"],
        "base_code_commit": read(ROOT / "package_manifest.json")["source_commit"],
        "entrypoint_sha256": sha(Path(__file__)),
        "reserve_env_sha256": sha(Path(__file__).with_name("reserve_prediction_env.py")),
        "action_constraint": config["action_constraint"],
        "search_plan_sha256": sha(Path(__file__).with_name("search_plan.json")),
        "candidate": candidate,
        "feature_provenance_sha256": (
            sha(Path(__file__).parent / "features/provenance.json") if family != "text" else None
        ),
        "config_sha256": config_sha,
        "checkpoint_sha256": sha(checkpoint),
        "seed": args.seed,
        "device": "cpu",
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "state_dim": config["state_dim"],
        "action_dim": config["action_dim"],
        "episodes": episodes,
        "env_steps": agent.env_steps,
        "gradient_steps": agent.gradient_steps,
        "best_development_validation": summary,
        "checkpoint_reload_matches_all_validation_episodes": True,
        "test_data_read": False,
        "wall_seconds_including_validation": perf_counter() - start,
        "runtime": collect_environment(),
    }
    with (output / "run.json").open("x", encoding="utf-8") as handle:
        json.dump(run, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"seed {args.seed} complete: best at episode {summary['episode']}, "
          f"validation {summary['mean_reward_per_request']:.4f}", flush=True)


if __name__ == "__main__":
    main()

