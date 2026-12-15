"""Train 3-D and 10-D DQNs at two budgets, then compare the 17 frozen methods."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter


SEEDS = (0, 1, 2)
BUDGETS = (200, 400)
LAMBDAS = (0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.5, 1)
ALPHAS = (0.01, 0.03, 0.06, 0.10, 0.20)
WORKERS = 6


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_worker(archive, output, budget, state_dim, seed, *, gamma=None):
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
    start = perf_counter()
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

    with ((output / "train.jsonl").open("w", encoding="utf-8") as train_log,
          (output / "loss.jsonl").open("w", encoding="utf-8") as loss_log,
          (output / "validation.jsonl").open("w", encoding="utf-8") as val_log):
        for episode in range(1, config["dqn"]["formal_episodes_per_seed"] + 1):
            rows = episode_rng.sample(train_rows, config["episode_length"])
            if state_dim == 3:
                env = MultiModelBudgetEnv(rows, config["models"], config["costs"], budget)
                metrics = train_episode(agent, env, loss_log)
            else:
                env = ReservePredictionRoutingEnv(config, rows, train.predictions_by_id)
                metrics = train_episode(agent, env, loss_log)
            train_log.write(json.dumps({"episode": episode, **metrics}, allow_nan=False) + "\n")
            if episode % config["dqn"]["validate_every_episodes"] != 0 and episode != config["dqn"]["formal_episodes_per_seed"]:
                continue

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
            if selected:
                best_rank, best_summary = rank, summary
                agent.save(checkpoint, {"validation": {k: v for k, v in summary.items() if k != "episode_results"}})
            val_log.write(json.dumps({"selected": selected, **summary}, allow_nan=False) + "\n")
            val_log.flush()
            if gamma is not None:
                print(f"Episode {episode}: score={summary['mean_reward_per_request']:.4f}, "
                      f"best={best_summary['mean_reward_per_request']:.4f}", flush=True)
        train_log.flush()
        loss_log.flush()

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
    run = {
        "budget": budget, "state_dim": state_dim, "seed": seed,
        "episodes": config["dqn"]["formal_episodes_per_seed"],
        "env_steps": agent.env_steps, "gradient_steps": agent.gradient_steps,
        "validation_manifest_sha256": provenance["validation_episode_manifest_sha256"],
        "training_prediction_source": "OOF" if state_dim == 10 else None,
        "test_data_read": False, "best": best_summary,
        "checkpoint_sha256": digest(checkpoint.read_bytes()),
        "config_sha256": config_sha, "reload_verified": True,
        "elapsed_seconds": perf_counter() - start,
        "torch_version": str(torch.__version__), "torch_threads": torch.get_num_threads(),
    }
    write_json(output / "run.json", run)
    return run


def load_base_validation_inputs(runtime):
    data_path = runtime / "data" / "val.jsonl"
    records = {}
    for line in data_path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            records[row["sample_id"]] = row
    manifest = read(runtime / "artifacts" / "protocol" / "val_episodes.json")
    return records, manifest, read(runtime / "config_frozen.json")


def evaluate_dqn_3d(agent, config, records, manifest):
    from src.multi_model_env import MultiModelBudgetEnv
    rows = []
    for episode in manifest["episodes"]:
        requests = [records[sid] for sid in episode["sample_ids"]]
        env = MultiModelBudgetEnv(requests, config["models"], config["costs"], config["budget"])
        obs, info = env.reset()
        while not env.done:
            action = agent.act(obs, info["action_mask"], epsilon=0.0)
            obs, _, _, _, info = env.step(action)
        rows.append({"episode_id": episode["episode_id"], "correct": info["total_reward"],
                     "cost": config["budget"] - info["remaining_budget"],
                     "coverage": sum(step["model_id"] is not None for step in env.ledger) / len(env.ledger)})
    return rows


def evaluate_dqn_10d(agent, config, val, manifest, predictions):
    from reserve_prediction_env import ReservePredictionRoutingEnv
    rows = []
    for episode in manifest["episodes"]:
        requests = [val.records_by_id[sid] for sid in episode["sample_ids"]]
        env = ReservePredictionRoutingEnv(config, requests, predictions)
        obs, info = env.reset()
        while not env.done:
            action = agent.act(obs, info["action_mask"], epsilon=0.0)
            obs, _, _, _, info = env.step(action)
        rows.append({"episode_id": episode["episode_id"], "correct": info["total_reward"],
                     "cost": config["budget"] - info["remaining_budget"], "coverage": 1.0})
    return rows


def run_all(archive, output):
    archive, output = Path(archive).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime = archive / "input_bundle" / "runtime"
    tuned = archive / "text_routing_tuned_test"
    sys.path[:0] = [str(runtime), str(runtime / "src"), str(tuned),
                    str(archive / "input_bundle" / "复习依据")]
    train_root = output / "training_runs"
    train_root.mkdir()
    worker_jobs = []
    for budget in BUDGETS:
        for state_dim in (3, 10):
            for seed in SEEDS:
                worker_jobs.append((budget, state_dim, seed))
    script = Path(__file__).resolve()
    active = {}
    runs = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        queue = iter(worker_jobs)
        def launch(job):
            budget, state_dim, seed = job
            name = f"budget_{budget}_{state_dim}d_seed_{seed}"
            run_dir = train_root / name
            log_path = train_root / f"{name}.stdout.log"
            log_handle = log_path.open("w", encoding="utf-8")
            command = [sys.executable, "-B", str(script), "--worker", str(archive), str(run_dir),
                       str(budget), str(state_dim), str(seed)]
            process = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT)
            active[pool.submit(process.wait)] = (job, process, log_handle, run_dir)

        for _ in range(min(WORKERS, len(worker_jobs))):
            launch(next(queue))
        while active:
            done = next(as_completed(active))
            job, process, log_handle, run_dir = active.pop(done)
            log_handle.close()
            if process.returncode != 0:
                raise RuntimeError(f"Training failed for {job}. See {run_dir.with_suffix('.stdout.log')}")
            runs.append(read(run_dir / "run.json"))
            print(f"Trained budget={job[0]} state={job[1]}d seed={job[2]} "
                  f"best_val={runs[-1]['best']['mean_reward_per_request']:.4f}", flush=True)
            try:
                launch(next(queue))
            except StopIteration:
                pass

    evaluate_budget_sweeps(archive, output)


def evaluate_budget_sweeps(archive, output):
    archive, output = Path(archive).resolve(), Path(output).resolve()
    runtime, delivery = archive / "input_bundle" / "runtime", archive / "input_bundle" / "delivery"
    tuned = archive / "text_routing_tuned_test"
    sys.path[:0] = [str(runtime), str(tuned), str(archive / "input_bundle" / "复习依据")]

    import torch
    from src.baselines_multi import make_policy, load_training_means
    from src.dqn_agent import GreedyDQNPolicy
    from src.text_prediction_inputs import load_delivery
    from predicted_policy_reference import PredictedReserveRule
    from score_search import GuidedDQN

    torch.set_num_threads(1)
    base, _, val, manifest, provenance = load_delivery(runtime, delivery)
    length_path = tuned / "features" / "val_length.json"
    feature_provenance = read(length_path.with_name("provenance.json"))
    assert feature_provenance["provenance"] == provenance
    assert digest(length_path.read_bytes()) == feature_provenance["files"][length_path.name]
    length = read(length_path)
    original_mixture = read(archive / "input_bundle" / "复习依据" / "selected_rules.json")[
        "static_mixture_probabilities"
    ]
    protocol = runtime / "artifacts" / "protocol"
    means_path = protocol / "training_means.json"
    if not means_path.is_file():
        means_path = archive / "v5_reference" / "artifacts" / "protocol" / "training_means.json"
    assert digest(means_path.read_bytes()) == read(protocol / "protocol_manifest.json")["files"]["training_means.json"]
    means = load_training_means(means_path, base["models"])
    training_rows = verify_completed_training(output / "training_runs", base, val, manifest, provenance)
    summaries, episodes_out, candidates_out, details_out = [], [], [], []

    for budget in BUDGETS:
        config = dict(base)
        config["budget"] = budget
        config["dqn"] = dict(base["dqn"])
        config["state_features"] = [
            f"remaining_budget/{budget}", "remaining_requests/100",
            "full_question_characters/1000",
            *[f"predicted_score_action_{i}" for i in range(7)],
        ]
        text_predictions = val.predictions_by_id
        length_predictions = length
        rules = {}
        for family, predictions in (("text", text_predictions), ("length", length_predictions)):
            family_candidates = []
            for penalty in LAMBDAS:
                results = replay_rule(config, val, manifest, predictions, penalty)
                score = mean([row["correct"] for row in results]) / config["episode_length"]
                spent = mean([row["cost"] for row in results])
                candidate = {"budget": budget, "family": family, "lambda": penalty,
                             "score": score, "mean_cost": spent}
                family_candidates.append(candidate)
                candidates_out.append(candidate)
            winner = min(family_candidates, key=lambda row: (-row["score"], row["mean_cost"], row["lambda"]))
            rules[family] = {**winner, "predictions": predictions}

        # Load the budget-specific 3-D and text-feature 10-D checkpoints.
        agents_3d, agents_10d = {}, {}
        for seed in SEEDS:
            agents_3d[seed] = load_agent(output / "training_runs" / f"budget_{budget}_3d_seed_{seed}")
            agents_10d[seed] = load_agent(output / "training_runs" / f"budget_{budget}_10d_seed_{seed}")

        # Select both prediction-rule mixtures on this budget's existing validation set.
        selected_alpha = {}
        for family in ("length", "text"):
            options = []
            rule = rules[family]
            for alpha in ALPHAS:
                per_seed = [
                    replay_guided(config, val, manifest, agents_10d[seed], text_predictions,
                                  rule["predictions"], rule["lambda"], alpha)
                    for seed in SEEDS
                ]
                flat = [row for seed_rows in per_seed for row in seed_rows]
                score = mean([row["correct"] for row in flat]) / config["episode_length"]
                spent = mean([row["cost"] for row in flat])
                option = {"budget": budget, "family": family, "lambda": rule["lambda"], "alpha": alpha,
                          "score": score, "mean_cost": spent, "seed_scores": [
                              mean([row["correct"] for row in seed_rows]) / config["episode_length"]
                              for seed_rows in per_seed
                          ]}
                options.append(option)
                details_out.append(option)
            selected_alpha[family] = min(options, key=lambda row: (
                -row["score"], row["mean_cost"], row["alpha"]
            ))

        method_runs = []
        for index in range(7):
            method_runs.append((f"fixed_{index}", None, None))
        for method in ("uniform_affordable", "reserve_random", "static_mixture"):
            for seed in SEEDS:
                policy = make_policy(method, config, training_means=means, probabilities=original_mixture)
                method_runs.append((method, seed, policy))
        method_runs.append(("reserve_mean_greedy", None,
                            make_policy("reserve_mean_greedy", config, training_means=means)))
        for seed, agent in agents_3d.items():
            method_runs.append(("dqn", seed, GreedyDQNPolicy(agent)))
        for family in ("text", "length"):
            rule = rules[family]
            method_runs.append((f"{family}_reserve_rule", None,
                                PredictedReserveRule(config["costs"], rule["lambda"])))
        for seed, agent in agents_10d.items():
            method_runs.append(("dqn_reserve", seed, agent))
        for family in ("length", "text"):
            rule, alpha = rules[family], selected_alpha[family]["alpha"]
            for seed, agent in agents_10d.items():
                method_runs.append((f"{family}_reserve_dqn", seed,
                                    GuidedDQN(agent, alpha, config["costs"], rule["lambda"])))
        method_runs = normalize_method_runs(method_runs, config, val, manifest, text_predictions, length_predictions)
        if len({row["method"] for row in method_runs}) != 17:
            raise RuntimeError(f"Expected 17 methods, got {len({row['method'] for row in method_runs})}")
        per_method = summarize_method_runs(method_runs)
        for rank, row in enumerate(per_method, start=1):
            row["budget"] = budget
            row["rank"] = rank
            row["cost_penalty"] = None
            row["q_weight"] = None
            summaries.append(row)
        by_method = {row["method"]: row for row in per_method}
        for family in ("length", "text"):
            rule, mixture = by_method[f"{family}_reserve_rule"], by_method[f"{family}_reserve_dqn"]
            rule["cost_penalty"] = mixture["cost_penalty"] = rules[family]["lambda"]
            mixture["q_weight"] = selected_alpha[family]["alpha"]
            assert round(rule["score"] * 2000) == round(rules[family]["score"] * 2000)
            assert rule["mean_cost"] == rules[family]["mean_cost"]
            assert round(mixture["score"] * 6000) == round(selected_alpha[family]["score"] * 6000)
            assert mixture["mean_cost"] == selected_alpha[family]["mean_cost"]
        episodes_out.extend({**row, "budget": budget} for row in method_runs)
        print(f"Budget {budget}: {per_method[0]['method']} tops validation at "
              f"{per_method[0]['score']:.4f}", flush=True)

    write_csv(output / "17_method_comparison.csv", summaries)
    write_csv(output / "validation_episodes.csv", episodes_out)
    write_csv(output / "lambda_candidates.csv", candidates_out)
    write_csv(output / "mixture_alpha_candidates.csv", details_out)
    write_csv(output / "training_checkpoints.csv", training_rows)
    paired = summarize_paired(episodes_out)
    write_csv(output / "hybrid_vs_rule.csv", paired)
    write_json(output / "summary.json", {
        "status": "EXPLORATORY_VALIDATION_ONLY",
        "budgets": list(BUDGETS), "methods_per_budget": 17, "train_seeds": list(SEEDS),
        "dqn_episodes_per_seed": base["dqn"]["formal_episodes_per_seed"],
        "validation_manifest_sha256": provenance["validation_episode_manifest_sha256"],
        "test_data_read": False,
        "lambda_candidates": list(LAMBDAS), "alpha_candidates": list(ALPHAS),
        "notes": [
            "Both 3-D DQN and text-prediction 10-D reserve DQN were retrained separately at each budget.",
            "Text/length lambda and mixed alpha were selected on the same existing validation split.",
            "Static-mixture probabilities remain the previously selected [0.25, 0, 0, 0.75, 0, 0, 0].",
            "Results are exploratory because the validation split has been reused in prior work.",
        ],
        "results": summaries,
        "paired_comparisons": paired,
    })


def load_agent(folder):
    from src.dqn_agent import DQNAgent
    config = read(folder / "config.json")
    config_sha = digest((folder / "config.json").read_bytes())
    agent = DQNAgent(config, config_sha256=config_sha, seed=read(folder / "run.json")["seed"], device="cpu")
    run = read(folder / "run.json")
    assert config_sha == run["config_sha256"]
    assert digest((folder / "best.pt").read_bytes()) == run["checkpoint_sha256"]
    agent.load(folder / "best.pt", config)
    return agent


def verify_completed_training(root, base, val, manifest, provenance):
    from src.dqn_agent import DQNAgent

    count = base["dqn"]["formal_episodes_per_seed"]
    interval = base["dqn"]["validate_every_episodes"]
    verified = []
    for budget in BUDGETS:
        for dim in (3, 10):
            for seed in SEEDS:
                folder = root / f"budget_{budget}_{dim}d_seed_{seed}"
                config_path = folder / "config.json"
                checkpoint = folder / "best.pt"
                config = read(config_path)
                assert (config["budget"], config["state_dim"]) == (budget, dim)
                assert config["dqn"] == base["dqn"] and config["costs"] == base["costs"]
                assert config["models"] == base["models"]
                training = [json.loads(line) for line in (folder / "train.jsonl").read_bytes().splitlines()]
                assert [row["episode"] for row in training] == list(range(1, count + 1))
                final = training[-1]
                assert final["env_steps"] == 50_000 and final["gradient_steps"] == 49_000
                assert all(row["requests"] == 100 and row["spent_cost"] <= budget for row in training)
                history = [json.loads(line) for line in (folder / "validation.jsonl").read_bytes().splitlines()]
                assert [row["episode"] for row in history] == list(range(interval, count + 1, interval))
                best = max(history, key=lambda row: (row["mean_correct_per_episode"], -row["mean_spent_cost"],
                                                     -row["episode"]))
                config_hash = digest(config_path.read_bytes())
                checkpoint_hash = digest(checkpoint.read_bytes())
                agent = DQNAgent(config, config_sha256=config_hash, seed=seed, device="cpu")
                metadata = agent.load(checkpoint, config)["validation"]
                assert metadata == {k: v for k, v in best.items() if k not in ("episode_results", "selected")}
                if dim == 3:
                    replayed = evaluate_dqn_3d(agent, config, val.records_by_id, manifest)
                else:
                    replayed = evaluate_dqn_10d(agent, config, val, manifest, val.predictions_by_id)
                assert replayed == best["episode_results"], folder
                run_path = folder / "run.json"
                audit = {
                    "budget": budget, "state_dim": dim, "seed": seed, "episodes": count,
                    "env_steps": final["env_steps"], "gradient_steps": final["gradient_steps"],
                    "validation_manifest_sha256": provenance["validation_episode_manifest_sha256"],
                    "training_prediction_source": "OOF" if dim == 10 else None,
                    "test_data_read": False, "best": {k: v for k, v in best.items() if k != "selected"},
                    "checkpoint_sha256": checkpoint_hash, "config_sha256": config_hash,
                    "reload_verified": True,
                }
                if run_path.exists():
                    run = read(run_path)
                    assert all(run[key] == value for key, value in audit.items()), folder
                else:
                    write_json(run_path, {**audit, "recovered_from_completed_training_logs": True})
                verified.append({
                    "budget": budget, "state_dim": dim, "seed": seed, "training_episodes": count,
                    "best_episode": best["episode"], "score": best["mean_reward_per_request"],
                    "mean_cost": best["mean_spent_cost"], "coverage": best["mean_coverage"],
                    "gradient_steps": final["gradient_steps"], "checkpoint_sha256": checkpoint_hash,
                })
    return verified


def summarize_paired(rows):
    out = []
    rng = random.Random(20261206)
    for budget in BUDGETS:
        for family in ("length", "text"):
            rule = {row["episode_id"]: row for row in rows
                    if row["budget"] == budget and row["method"] == f"{family}_reserve_rule"}
            mixed = [row for row in rows if row["budget"] == budget and row["method"] == f"{family}_reserve_dqn"]
            assert len(rule) == 20 and len(mixed) == 60
            deltas = []
            for eid, baseline in rule.items():
                same_episode = [row for row in mixed if row["episode_id"] == eid]
                assert {row["training_seed"] for row in same_episode} == set(SEEDS)
                # Each episode contains 100 questions, so the correct-count delta is in percentage points.
                deltas.append(mean(row["correct"] for row in same_episode) - baseline["correct"])
            resampled = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(10_000))
            out.append({
                "budget": budget, "family": family,
                "rule_score": mean(row["score"] for row in rule.values()),
                "hybrid_score": mean(row["score"] for row in mixed),
                "hybrid_minus_rule_pp": mean(deltas),
                "descriptive_bootstrap_95_low_pp": resampled[250],
                "descriptive_bootstrap_95_high_pp": resampled[9749],
                "rule_mean_cost": mean(row["cost"] for row in rule.values()),
                "hybrid_mean_cost": mean(row["cost"] for row in mixed),
                "wins": sum(delta > 0 for delta in deltas),
                "ties": sum(delta == 0 for delta in deltas),
                "losses": sum(delta < 0 for delta in deltas),
            })
    return out


def replay_rule(config, val, manifest, predictions, penalty):
    from predicted_policy_reference import PredictedReserveRule
    from src.prediction_routing_env import PredictionRoutingEnv
    from src.multi_model_env import make_policy_info
    policy = PredictedReserveRule(config["costs"], penalty)
    out = []
    for episode in manifest["episodes"]:
        requests = [val.records_by_id[sid] for sid in episode["sample_ids"]]
        env = PredictionRoutingEnv(requests, config["models"], config["costs"], config["budget"], predictions)
        obs, info = env.reset()
        while not env.done:
            action = policy.act(obs, make_policy_info(info))
            obs, _, _, _, info = env.step(action)
        out.append({"method": "rule", "seed": None, "episode_id": episode["episode_id"],
                    "correct": info["total_reward"], "score": info["total_reward"] / config["episode_length"],
                    "cost": config["budget"] - info["remaining_budget"], "coverage": 1.0})
    return out


def replay_guided(config, val, manifest, agent, state_predictions, prior_predictions, penalty, alpha):
    from score_search import GuidedDQN
    from reserve_prediction_env import ReservePredictionRoutingEnv
    from src.multi_model_env import make_policy_info
    policy = GuidedDQN(agent, alpha, config["costs"], penalty)
    out = []
    for episode in manifest["episodes"]:
        requests = [val.records_by_id[sid] for sid in episode["sample_ids"]]
        env = ReservePredictionRoutingEnv(config, requests, state_predictions)
        obs, info = env.reset()
        while not env.done:
            sample_id = requests[len(env.ledger)]["sample_id"]
            action = policy.act(obs, make_policy_info(info), prior_predictions[sample_id])
            obs, _, _, _, info = env.step(action)
        out.append({"method": "guided", "seed": agent.seed, "episode_id": episode["episode_id"],
                    "correct": info["total_reward"], "score": info["total_reward"] / config["episode_length"],
                    "cost": config["budget"] - info["remaining_budget"], "coverage": 1.0})
    return out


def normalize_method_runs(method_runs, config, val, manifest, text_predictions, length_predictions):
    from src.multi_model_env import MultiModelBudgetEnv, make_policy_info
    from src.evaluate_multi import EPISODE_SEED_STRIDE
    from src.dqn_agent import GreedyDQNPolicy
    from src.prediction_routing_env import PredictionRoutingEnv
    from reserve_prediction_env import ReservePredictionRoutingEnv
    rows = []
    for method, seed, policy in method_runs:
        if method.startswith("fixed_"):
            indices = [None]
        else:
            indices = [seed]
        for policy_seed in indices:
            agent = None
            if method == "dqn":
                agent = policy.agent
            elif method == "dqn_reserve":
                agent = policy
            guided = method.endswith("_reserve_dqn")
            reserve_rule = method.endswith("_reserve_rule")
            if method.endswith("_reserve_dqn") or method == "dqn_reserve":
                state_predictions = text_predictions
            else:
                state_predictions = text_predictions if "text" in method else length_predictions
            action_predictions = text_predictions if "text" in method else length_predictions
            for episode_index, ep in enumerate(manifest["episodes"]):
                requests = [val.records_by_id[sid] for sid in ep["sample_ids"]]
                if method.startswith("fixed_") or method in (
                    "uniform_affordable", "reserve_random", "static_mixture", "reserve_mean_greedy", "dqn"
                ):
                    env = MultiModelBudgetEnv(requests, config["models"], config["costs"], config["budget"])
                    obs, info = env.reset()
                    if method.startswith("fixed_"):
                        action_index = int(method.split("_")[1])
                        while not env.done:
                            action = action_index if info["action_mask"][action_index] else config["skip_action"]
                            obs, _, _, _, info = env.step(action)
                    else:
                        if method == "dqn":
                            policy = GreedyDQNPolicy(agent)
                        if method in ("uniform_affordable", "reserve_random", "static_mixture"):
                            policy.reset((policy_seed or 0) * EPISODE_SEED_STRIDE + episode_index)
                        while not env.done:
                            if method == "dqn":
                                action = agent.act(obs, info["action_mask"], epsilon=0.0)
                            else:
                                action = policy.act(obs, make_policy_info(info))
                            obs, _, _, _, info = env.step(action)
                else:
                    if reserve_rule:
                        env = PredictionRoutingEnv(requests, config["models"], config["costs"],
                                                   config["budget"], state_predictions)
                    else:
                        env = ReservePredictionRoutingEnv(config, requests, state_predictions)
                    obs, info = env.reset()
                    while not env.done:
                        public = make_policy_info(info)
                        if guided:
                            probabilities = action_predictions[requests[len(env.ledger)]["sample_id"]]
                            action = policy.act(obs, public, probabilities)
                        elif method == "dqn_reserve":
                            action = agent.act(obs, info["action_mask"], epsilon=0.0)
                        elif reserve_rule:
                            action = policy.act(obs, public)
                        else:
                            raise RuntimeError(f"Unhandled method {method}")
                        obs, _, _, _, info = env.step(action)
                rows.append({
                    "method": method,
                    "training_seed": policy_seed if method.startswith("dqn") or guided else None,
                    "policy_seed": policy_seed if method in ("uniform_affordable", "reserve_random", "static_mixture") else None,
                    "episode_id": ep["episode_id"],
                    "correct": info["total_reward"], "score": info["total_reward"] / config["episode_length"],
                    "cost": config["budget"] - info["remaining_budget"],
                    "coverage": sum(step["model_id"] is not None for step in env.ledger) / len(env.ledger),
                })
    return rows


def summarize_method_runs(rows):
    methods = sorted({row["method"] for row in rows})
    out = []
    for method in methods:
        selected = [row for row in rows if row["method"] == method]
        seed_key = "policy_seed" if method in ("uniform_affordable", "reserve_random", "static_mixture") else "training_seed"
        seeds = sorted({row[seed_key] for row in selected if row[seed_key] is not None})
        seed_scores = [
            mean([row["score"] for row in selected if row[seed_key] == seed])
            for seed in seeds
        ]
        out.append({
            "method": method,
            "groups": len(seeds) if seeds else 1,
            "score": sum(row["correct"] for row in selected) / (100 * len(selected)),
            "seed_std": stdev(seed_scores) if len(seed_scores) > 1 else None,
            "mean_cost": mean(row["cost"] for row in selected),
            "coverage": mean(row["coverage"] for row in selected),
            "seed_0": seed_scores[seeds.index(0)] if 0 in seeds else None,
            "seed_1": seed_scores[seeds.index(1)] if 1 in seeds else None,
            "seed_2": seed_scores[seeds.index(2)] if 2 in seeds else None,
        })
    return sorted(out, key=lambda row: (-row["score"], row["mean_cost"], row["method"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=5, metavar=("ARCHIVE", "OUTPUT", "BUDGET", "STATE_DIM", "SEED"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--gamma", type=float, help="Override the discount factor for a single worker")
    args = parser.parse_args()
    if args.worker:
        archive, output, budget, state_dim, seed = args.worker
        result = train_worker(archive, output, int(budget), int(state_dim), int(seed), gamma=args.gamma)
        print(f"Completed {budget}/{state_dim}d seed {seed}: {result['elapsed_seconds']:.1f}s")
        return
    if args.archive is None or args.output is None:
        parser.error("--archive and --output are required")
    if args.gamma is not None:
        parser.error("--gamma requires --worker")
    if args.evaluate_only:
        evaluate_budget_sweeps(args.archive, args.output)
    else:
        run_all(args.archive, args.output)


if __name__ == "__main__":
    main()
