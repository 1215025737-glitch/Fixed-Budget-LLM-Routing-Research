"""Freshly retrain both DQN variants at budget 300, gamma .99, then rank 17 methods."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from statistics import mean, stdev
from time import perf_counter

import train_and_compare_two_budgets as original


WORKSPACE = Path(__file__).resolve().parents[1]
ARCHIVE = WORKSPACE / "work/github_final_archive_20261118/七模型路由实验_最终版_20261117"
OUTPUT = WORKSPACE / "outputs/预算300_gamma099_严格从头重训17策略比较"
BUDGET = 300
GAMMA = 0.99
SEEDS = (0, 1, 2)
STATE_DIMS = (3, 10)
WORKERS = 6


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_worker(job):
    budget, state_dim, seed = job
    folder = OUTPUT / "training_runs" / f"budget_{budget}_{state_dim}d_seed_{seed}"
    log_path = OUTPUT / "training_runs" / f"budget_{budget}_{state_dim}d_seed_{seed}.stdout.log"
    if folder.exists() or log_path.exists():
        raise FileExistsError(f"Fresh retraining output already exists: {folder}")
    command = [sys.executable, "-B", str(Path(original.__file__).resolve()), "--worker",
               str(ARCHIVE), str(folder), str(budget), str(state_dim), str(seed), "--gamma", str(GAMMA)]
    with log_path.open("x", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    run = original.read(folder / "run.json")
    if run["budget"] != BUDGET or run["seed"] != seed or run["episodes"] != 500:
        raise RuntimeError(f"Unexpected run metadata in {folder}")
    config = original.read(folder / "config.json")
    if config["dqn"]["gamma"] != GAMMA:
        raise RuntimeError(f"Unexpected discount factor in {folder}")
    return run


def training_phase():
    (OUTPUT / "training_runs").mkdir(parents=True, exist_ok=False)
    jobs = [(BUDGET, dim, seed) for dim in STATE_DIMS for seed in SEEDS]
    runs = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(run_worker, job): job for job in jobs}
        for done in as_completed(futures):
            run = done.result()
            runs.append(run)
            print(f"Trained 300/{run['state_dim']}d seed {run['seed']} from scratch, "
                  f"gamma={GAMMA}, best_val={run['best']['mean_reward_per_request']:.4f}, "
                  f"elapsed={run['elapsed_seconds']:.1f}s", flush=True)
    return sorted(runs, key=lambda row: (row["state_dim"], row["seed"]))


def validation_and_test_phase(training_runs):
    archive = ARCHIVE
    runtime = archive / "input_bundle/runtime"
    tuned = archive / "text_routing_tuned_test"
    sys.path[:0] = [str(runtime), str(runtime / "src"), str(tuned), str(archive / "input_bundle/复习依据")]

    import torch
    from src.baselines_multi import make_policy, load_training_means
    from src.dqn_agent import DQNAgent
    from src.evaluate_multi import EPISODE_SEED_STRIDE
    from src.multi_model_env import MultiModelBudgetEnv, make_policy_info
    from src.prediction_routing_env import PredictionRoutingEnv
    from src.text_prediction_inputs import load_delivery
    from predicted_policy_reference import PredictedReserveRule
    from reserve_prediction_env import ReservePredictionRoutingEnv
    from score_search import GuidedDQN

    torch.set_num_threads(1)
    base, _, val, val_manifest, provenance = load_delivery(runtime, archive / "input_bundle/delivery")
    config = {**base, "budget": BUDGET, "dqn": {**base["dqn"], "gamma": GAMMA}}
    length_path = tuned / "features/val_length.json"
    length = original.read(length_path)
    feature_provenance = original.read(tuned / "features/provenance.json")
    if feature_provenance["provenance"] != provenance:
        raise RuntimeError("Length prediction provenance mismatch")
    if original.digest(length_path.read_bytes()) != feature_provenance["files"][length_path.name]:
        raise RuntimeError("Length prediction hash mismatch")
    text_predictions = val.predictions_by_id

    means_path = runtime / "artifacts/protocol/training_means.json"
    if not means_path.is_file():
        means_path = archive / "v5_reference/artifacts/protocol/training_means.json"
    means = load_training_means(means_path, base["models"])
    mixture = original.read(archive / "input_bundle/复习依据/selected_rules.json")["static_mixture_probabilities"]

    rules = {}
    lambda_rows = []
    for family, predictions in (("text", text_predictions), ("length", length)):
        candidates = []
        for penalty in original.LAMBDAS:
            episode_rows = original.replay_rule(config, val, val_manifest, predictions, penalty)
            score = mean(row["correct"] for row in episode_rows) / config["episode_length"]
            spent = mean(row["cost"] for row in episode_rows)
            candidate = {"family": family, "lambda": penalty, "score": score, "mean_cost": spent}
            candidates.append(candidate)
            lambda_rows.append(candidate)
        winner = min(candidates, key=lambda row: (-row["score"], row["mean_cost"], row["lambda"]))
        rules[family] = {**winner, "predictions": predictions}

    agents = {3: {}, 10: {}}
    checkpoint_rows = []
    for dim in STATE_DIMS:
        for seed in SEEDS:
            folder = OUTPUT / "training_runs" / f"budget_{BUDGET}_{dim}d_seed_{seed}"
            cfg = original.read(folder / "config.json")
            run = original.read(folder / "run.json")
            if cfg["dqn"]["gamma"] != GAMMA or cfg["budget"] != BUDGET:
                raise RuntimeError(f"Checkpoint config is not the requested fresh run: {folder}")
            agent = DQNAgent(cfg, config_sha256=run["config_sha256"], seed=seed, device="cpu")
            agent.load(folder / "best.pt", cfg)
            agents[dim][seed] = agent
            checkpoint_rows.append({"state_dim": dim, "seed": seed,
                                     "selected_episode": run["best"]["episode"],
                                     "validation_score": run["best"]["mean_reward_per_request"],
                                     "checkpoint_sha256": run["checkpoint_sha256"],
                                     "config_sha256": run["config_sha256"]})

    alpha_rows = []
    alphas = {}
    for family in ("length", "text"):
        rule = rules[family]
        candidates = []
        for alpha in original.ALPHAS:
            per_seed = [
                original.replay_guided(config, val, val_manifest, agents[10][seed],
                                       text_predictions, rule["predictions"], rule["lambda"], alpha)
                for seed in SEEDS
            ]
            all_rows = [row for rows in per_seed for row in rows]
            candidate = {"family": family, "lambda": rule["lambda"], "alpha": alpha,
                         "score": mean(row["correct"] for row in all_rows) / config["episode_length"],
                         "mean_cost": mean(row["cost"] for row in all_rows),
                         "seed_scores": [mean(row["correct"] for row in rows) / config["episode_length"]
                                         for rows in per_seed]}
            candidates.append(candidate)
            alpha_rows.append(candidate)
        alphas[family] = min(candidates, key=lambda row: (-row["score"], row["mean_cost"], row["alpha"]))

    def load_manifest_data(split):
        source = archive / "v5_reference/data"
        plan = original.read(source / "manifest.json")
        file_path = source / f"{split}.jsonl"
        manifest_path = source / plan[f"{split}_manifest_path"]
        records = {row["sample_id"]: row for row in
                   (json.loads(line) for line in file_path.read_bytes().splitlines())}
        episode_manifest = original.read(manifest_path)
        sample_ids = [sid for ep in episode_manifest["episodes"] for sid in ep["sample_ids"]]
        if split == "test" and (len(set(sample_ids)) != 2000 or len(episode_manifest["episodes"]) != 20):
            raise RuntimeError("Historical test protocol mismatch")
        return records, episode_manifest, sample_ids

    def evaluate_split(split):
        if split == "val":
            records, manifest = val.records_by_id, val_manifest
            sample_ids = [sid for ep in manifest["episodes"] for sid in ep["sample_ids"]]
            text = text_predictions
            length_scores = length
        else:
            repo = archive / "v5_reference"
            plan = original.read(repo / "artifacts/final_run_plan.json")
            test_file = repo / "data/test.jsonl"
            manifest_path = repo / plan["test_manifest_path"]
            if original.digest(test_file.read_bytes()) != plan["frozen_file_hashes"]["data/test.jsonl"]:
                raise RuntimeError("The frozen historical test file has changed")
            if original.digest(manifest_path.read_bytes()) != plan["test_manifest_sha256"]:
                raise RuntimeError("The frozen historical episode manifest has changed")
            records = {row["sample_id"]: row for row in
                       (json.loads(line) for line in test_file.read_bytes().splitlines())}
            manifest = original.read(manifest_path)
            sample_ids = [sid for ep in manifest["episodes"] for sid in ep["sample_ids"]]
            recorded = original.read(tuned / "recorded_test/predictions.json")
            text, length_scores = recorded["text"], recorded["length"]
            if len(set(sample_ids)) != 2000 or len(manifest["episodes"]) != 20:
                raise RuntimeError("Historical test episode protocol mismatch")
        result_rows = []

        def record(method, seed, episode_id, env, info):
            spent = config["budget"] - info["remaining_budget"]
            served = sum(step["model_id"] is not None for step in env.ledger)
            result_rows.append({"method": method, "seed": seed, "episode_id": episode_id,
                                "correct": info["total_reward"], "score": info["total_reward"] / 100,
                                "cost": spent, "coverage": served / 100})

        def replay_methods(methods):
            for method, seed, policy, family, reserve in methods:
                for episode_index, episode in enumerate(manifest["episodes"]):
                    ids = episode["sample_ids"]
                    requests = [records[sid] for sid in ids]
                    state_pred = text if family in ("text", "base") else length_scores
                    if reserve:
                        env = ReservePredictionRoutingEnv(config, requests, state_pred)
                    elif family == "base":
                        env = MultiModelBudgetEnv(requests, config["models"], config["costs"], config["budget"])
                    else:
                        env = PredictionRoutingEnv(requests, config["models"], config["costs"], config["budget"],
                                                  state_pred)
                    if method in ("uniform_affordable", "reserve_random", "static_mixture"):
                        policy.reset((seed or 0) * EPISODE_SEED_STRIDE + episode_index)
                    obs, info = env.reset()
                    while not env.done:
                        public = make_policy_info(info)
                        sid = ids[len(env.ledger)]
                        if method.startswith("fixed_"):
                            action_index = int(method.split("_")[1])
                            action = action_index if info["action_mask"][action_index] else config["skip_action"]
                        elif method == "dqn" or method == "dqn_reserve":
                            action = policy.act(obs, info["action_mask"], epsilon=0.0)
                        elif method.endswith("_reserve_dqn"):
                            action = policy.act(obs, public, (text if family == "text" else length_scores)[sid])
                        else:
                            action = policy.act(obs, public)
                        obs, _, _, _, info = env.step(action)
                    record(method, seed, episode["episode_id"], env, info)

        method_runs = []
        for index in range(7):
            method_runs.append((f"fixed_{index}", None, None, "base", False))
        for method in ("uniform_affordable", "reserve_random", "static_mixture"):
            for seed in SEEDS:
                policy = make_policy(method, config, training_means=means, probabilities=mixture)
                method_runs.append((method, seed, policy, "base", False))
        method_runs.append(("reserve_mean_greedy", None,
                            make_policy("reserve_mean_greedy", config, training_means=means), "base", False))
        for seed in SEEDS:
            method_runs.append(("dqn", seed, agents[3][seed], "base", False))
        for family in ("length", "text"):
            rule = rules[family]
            policy = PredictedReserveRule(config["costs"], rule["lambda"])
            method_runs.append((f"{family}_reserve_rule", None, policy, family, False))
        for seed in SEEDS:
            method_runs.append(("dqn_reserve", seed, agents[10][seed], "text", True))
        for family in ("length", "text"):
            for seed in SEEDS:
                rule, alpha = rules[family], alphas[family]["alpha"]
                policy = GuidedDQN(agents[10][seed], alpha, config["costs"], rule["lambda"])
                method_runs.append((f"{family}_reserve_dqn", seed, policy, family, True))
        if len(method_runs) != 31 or len({run[0] for run in method_runs}) != 17:
            raise RuntimeError(f"Expected 31 run variants representing 17 methods, got {len(method_runs)}")
        replay_methods(method_runs)
        summaries = []
        for method in sorted({row["method"] for row in result_rows}):
            group = [row for row in result_rows if row["method"] == method]
            seed_key = "seed"
            seeds = sorted({row[seed_key] for row in group if row[seed_key] is not None})
            seed_scores = [mean(row["score"] for row in group if row[seed_key] == seed) for seed in seeds]
            summaries.append({
                "method": method, "groups": len(seeds) if seeds else 1,
                "score": mean(row["correct"] for row in group) / 100,
                "seed_std": stdev(seed_scores) if len(seed_scores) > 1 else None,
                "mean_cost": mean(row["cost"] for row in group),
                "coverage": mean(row["coverage"] for row in group),
                **{f"seed_{s}": seed_scores[seeds.index(s)] if s in seeds else None for s in SEEDS},
            })
        summaries.sort(key=lambda row: (-row["score"], row["mean_cost"], row["method"]))
        return summaries, result_rows

    validation_rank, validation_rows = evaluate_split("val")
    # Validation choices are now fixed before any test scores are computed.
    test_rank, test_rows = evaluate_split("test")
    return validation_rank, validation_rows, test_rank, test_rows, lambda_rows, alpha_rows, rules, alphas, checkpoint_rows


def main():
    global GAMMA, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--output-name")
    args = parser.parse_args()
    if not 0 <= args.gamma <= 1:
        parser.error("--gamma must be between 0 and 1")
    GAMMA = args.gamma
    if args.output_name:
        OUTPUT = WORKSPACE / "outputs" / args.output_name
    elif GAMMA != 0.99:
        OUTPUT = WORKSPACE / "outputs" / f"预算300_gamma{int(round(GAMMA * 100)):03d}_严格从头重训17策略比较"
    if args.evaluate_only:
        if not OUTPUT.is_dir():
            raise FileNotFoundError(OUTPUT)
        runs = [original.read(OUTPUT / "training_runs" / f"budget_{BUDGET}_{dim}d_seed_{seed}" / "run.json")
                for dim in STATE_DIMS for seed in SEEDS]
        if len(runs) != 6 or any(row["episodes"] != 500 or row["budget"] != BUDGET for row in runs):
            raise RuntimeError("The fresh training set is incomplete or has unexpected metadata")
        run_dirs = [OUTPUT / "training_runs" / f"budget_{BUDGET}_{dim}d_seed_{seed}"
                    for dim in STATE_DIMS for seed in SEEDS]
        started_at = min((folder / "config.json").stat().st_ctime for folder in run_dirs)
        finished_at = max((folder / "run.json").stat().st_mtime for folder in run_dirs)
        training_wall_seconds = max(0.0, finished_at - started_at)
    else:
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        OUTPUT.mkdir(parents=True)
        started = perf_counter()
        runs = training_phase()
        training_wall_seconds = perf_counter() - started
    validation_rank, validation_rows, test_rank, test_rows, lambda_rows, alpha_rows, rules, alphas, checkpoints = validation_and_test_phase(runs)

    for index, row in enumerate(validation_rank, start=1):
        row["rank"] = index
    for index, row in enumerate(test_rank, start=1):
        row["rank"] = index
    write_csv(OUTPUT / "validation_17_strategies.csv", validation_rank)
    write_csv(OUTPUT / "validation_episode_results.csv", validation_rows)
    write_csv(OUTPUT / "test_17_strategies.csv", test_rank)
    write_csv(OUTPUT / "test_episode_results.csv", test_rows)
    write_csv(OUTPUT / "lambda_selection.csv", lambda_rows)
    write_csv(OUTPUT / "mixture_alpha_selection.csv", alpha_rows)
    write_csv(OUTPUT / "checkpoints.csv", checkpoints)
    summary = {
        "status": f"EXPLORATORY_REUSED_TEST_GAMMA_{GAMMA:.2f}_RETRAIN_FROM_SCRATCH",
        "dataset": "HellaSwag seven-model budget-routing replay",
        "budget": BUDGET, "gamma": GAMMA, "seeds": SEEDS, "state_dims_retrained": STATE_DIMS,
        "train_jobs": len(runs), "train_episodes_per_job": 500,
        "training_wall_seconds": training_wall_seconds,
        "training_compute_seconds_sum_of_runs": sum(r["elapsed_seconds"] for r in runs),
        "training_seconds_per_run": {f"{r['state_dim']}d_seed_{r['seed']}": r["elapsed_seconds"] for r in runs},
        "all_runs_fresh_random_initialization": True,
        "training_execution_mode": "fresh_training_then_separate_ranking_replay",
        "test_scores_read_after_validation_selection": True,
        "validation_method_count": len(validation_rank), "test_method_count": len(test_rank),
        "validation_ranking": validation_rank, "test_ranking": test_rank,
        "selected_rule_lambdas": {family: row["lambda"] for family, row in rules.items()},
        "selected_mixture_alphas": {family: row["alpha"] for family, row in alphas.items()},
        "test_was_used_in_prior_work": True,
        "note": "The 2,000-question historical test set has been reused. This is an exploratory reranking, not an independent confirmation.",
    }
    write_json(OUTPUT / "summary.json", summary)
    print(f"Completed fresh gamma={GAMMA:.2f} retraining and 17-method rankings.", flush=True)


if __name__ == "__main__":
    main()
