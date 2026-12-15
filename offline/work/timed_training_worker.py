"""Timed copy of train_worker. Same training and checkpoint selection, separate phase timers."""
import json
import random
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter_ns as clock
from train_and_compare_two_budgets import (digest, write_csv, write_json, load_base_validation_inputs,
                                           evaluate_dqn_3d, evaluate_dqn_10d)


def measured_run(archive, output, budget, state_dim, seed, *, gamma, warm=False):
    archive = Path(archive).resolve()
    output = Path(output).resolve()
    runtime = archive / "input_bundle" / "runtime"
    delivery = archive / "input_bundle" / "delivery"
    tuned = archive / "text_routing_tuned_test"
    sys.path[:0] = [str(runtime), str(runtime / "src"), str(tuned),
                    str(archive / "input_bundle" / "复习依据")]

    import torch
    from src.dqn_agent import DQNAgent, GreedyDQNPolicy
    from src.multi_model_env import MultiModelBudgetEnv
    from src.train_dqn import train_episode
    from src.text_prediction_inputs import load_delivery
    from reserve_prediction_env import ReservePredictionRoutingEnv, validate_reserve

    torch.set_num_threads(1)
    from src import train_dqn
    normal_writer = train_dqn.write_jsonl
    def buffered_write(buffer, record):
        buffer.append(record)
    # Keep metrics unchanged, but defer serialization and disk writes until after the timer.
    train_dqn.write_jsonl = buffered_write
    start_ns = clock()
    base, train, val, manifest, provenance = load_delivery(runtime, delivery)
    config = dict(base)
    config["models"], config["costs"], config["dqn"] = list(base["models"]), list(base["costs"]), dict(base["dqn"])
    if gamma is not None:
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        config["dqn"]["gamma"] = gamma
    config.update(
        budget=budget,
        version=f"budget-{budget}-dqn-{state_dim}d-v1",
        status="EXPLORATORY_BUDGET_VALIDATION",
        scope="budget_specific_validation",
    )
    if state_dim == 3:
        config["state_version"] = "budget_progress_charlen_v1"
        config["state_features"] = [
            f"remaining_budget/{budget}", "remaining_requests/initial_request_count",
            "current_full_prompt_characters/1000",
        ]
        config["state_dim"] = 3
        config.pop("action_constraint", None)
    else:
        config["state_features"] = [
            f"remaining_budget/{budget}", "remaining_requests/100",
            "full_question_characters/1000",
            *[f"predicted_score_action_{i}" for i in range(7)],
        ]
        config["state_dim"] = 10
        config["action_constraint"] = "reserve_minimum_cost_for_remaining_requests"
    config["budget"] = budget
    if warm:
        config["dqn"]["formal_episodes_per_seed"] = 25
    config_bytes = (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "config.json"
    config_path.write_bytes(config_bytes)
    config_sha = digest(config_bytes)
    agent = DQNAgent(config, config_sha256=config_sha, seed=seed, device="cpu")
    episode_rng = random.Random(f"dqn-training-episodes:{seed}")
    train_rows = list(train.records_by_id.values())
    checkpoint = output / "best.pt"
    best_rank, best_summary = None, None

    phases = []
    setup_end = clock()
    with ((output / "train.jsonl").open("w", encoding="utf-8") as train_log,
          (output / "loss.jsonl").open("w", encoding="utf-8") as loss_log,
          (output / "validation.jsonl").open("w", encoding="utf-8") as val_log):
        for episode in range(1, config["dqn"]["formal_episodes_per_seed"] + 1):
            buffered = []
            t0 = clock()
            rows = episode_rng.sample(train_rows, config["episode_length"])
            if state_dim == 3:
                env = MultiModelBudgetEnv(rows, config["models"], config["costs"], budget)
                metrics = train_episode(agent, env, buffered)
            else:
                env = ReservePredictionRoutingEnv(config, rows, train.predictions_by_id)
                metrics = train_episode(agent, env, buffered)
            t1 = clock()
            phase = dict(episode=episode, train_start_ns=t0, train_end_ns=t1, validation_ns=0,
                         updates=metrics["updates"], requests=metrics["requests"])
            phases.append(phase)
            for loss in buffered:
                normal_writer(loss_log, loss)
            train_log.write(json.dumps({"episode": episode, **metrics}, allow_nan=False) + "\n")
            if episode % config["dqn"]["validate_every_episodes"] != 0 and episode != config["dqn"]["formal_episodes_per_seed"]:
                continue

            tv = clock()
            validation_rows = []
            for validation_episode in manifest["episodes"]:
                sample_ids = validation_episode["sample_ids"]
                requests = [val.records_by_id[sid] for sid in sample_ids]
                if state_dim == 3:
                    env = MultiModelBudgetEnv(requests, config["models"], config["costs"], budget)
                else:
                    env = ReservePredictionRoutingEnv(config, requests, val.predictions_by_id)
                obs, info = env.reset()
                while not env.done:
                    action = agent.act(obs, info["action_mask"], epsilon=0.0)
                    obs, _, _, _, info = env.step(action)
                spent = budget - info["remaining_budget"]
                validation_rows.append({
                    "episode_id": validation_episode["episode_id"],
                    "correct": info["total_reward"], "cost": spent,
                    "coverage": sum(step["model_id"] is not None for step in env.ledger) / len(env.ledger),
                })
            reward = mean(row["correct"] for row in validation_rows)
            cost = mean(row["cost"] for row in validation_rows)
            rank = (reward, -cost, -episode)
            selected = best_rank is None or rank > best_rank
            summary = {
                "episode": episode, "mean_correct_per_episode": reward,
                "mean_reward_per_request": reward / config["episode_length"],
                "mean_spent_cost": cost,
                "mean_coverage": mean(row["coverage"] for row in validation_rows),
                "episode_results": validation_rows,
            }
            phase["validation_ns"] = clock() - tv
            if selected:
                best_rank, best_summary = rank, summary
                agent.save(checkpoint, {"validation": {k: v for k, v in summary.items() if k != "episode_results"}})
            val_log.write(json.dumps({"selected": selected, **summary}, allow_nan=False) + "\n")
            val_log.flush()
            if gamma is not None and seed == 0 and state_dim == 10:
                print(f"Episode {episode}: score={summary['mean_reward_per_request']:.4f}, "
                      f"best={best_summary['mean_reward_per_request']:.4f}", flush=True)
        train_log.flush()
        loss_log.flush()

    train_dqn.write_jsonl = normal_writer
    tr = clock()
    restored = DQNAgent(config, config_sha256=config_sha, seed=seed, device="cpu")
    restored.load(checkpoint, config)
    if state_dim == 3:
        records, _, _ = load_base_validation_inputs(runtime)
        verify = evaluate_dqn_3d(restored, config, records, manifest)
    else:
        verify = evaluate_dqn_10d(restored, config, val, manifest, val.predictions_by_id)
    expected = best_summary["episode_results"]
    if verify != expected:
        raise RuntimeError(f"Reloaded best.pt does not reproduce validation for {budget}/{state_dim}/{seed}")
    finish = clock()
    write_csv(output / "phases.csv", phases)
    run = {
        "warmup": warm, "start_ns": start_ns, "end_ns": finish,
        "wall_s": (finish - start_ns) / 1e9,
        "setup_s": (setup_end - start_ns) / 1e9,
        "train_s": sum(p["train_end_ns"]-p["train_start_ns"] for p in phases) / 1e9,
        "validation_s": sum(p["validation_ns"] for p in phases) / 1e9,
        "reload_s": (finish-tr) / 1e9,
        "budget": budget, "state_dim": state_dim, "seed": seed,
        "episodes": config["dqn"]["formal_episodes_per_seed"],
        "env_steps": agent.env_steps, "gradient_steps": agent.gradient_steps,
        "validation_manifest_sha256": provenance["validation_episode_manifest_sha256"],
        "training_prediction_source": "OOF" if state_dim == 10 else None,
        "test_data_read": False, "best": best_summary,
        "checkpoint_sha256": digest(checkpoint.read_bytes()),
        "config_sha256": config_sha, "reload_verified": True,
        "elapsed_seconds": (finish-start_ns) / 1e9,
        "torch_version": str(torch.__version__), "torch_threads": torch.get_num_threads(),
    }
    write_json(output / "run.json", run)
    return run


