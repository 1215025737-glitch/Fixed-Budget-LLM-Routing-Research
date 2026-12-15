import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parent
RANDOM = {"uniform_affordable", "reserve_random", "static_mixture"}

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def save(path, payload):
    with path.open("x", encoding="utf-8") as out:
        json.dump(payload, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")

def csv_rows(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def candidate_dir(candidate, seed):
    if candidate == "c00":
        return ROOT.parent / "text_routing_reserve_dev" / "runs" / f"seed_{seed}"
    return ROOT / "runs" / candidate / f"seed_{seed}"

def selection(root, plan, feature, proposal_config, provenance):
    table, details = [], {}
    for candidate in plan["candidates"]:
        selected = []
        for seed in plan["seeds"]:
            folder = candidate_dir(candidate["id"], seed)
            run = read(folder / "run.json")
            cfg = read(folder / "config.json")
            assert all(run[key] == value for key, value in provenance.items() if key != "status")
            assert run["seed"] == seed and run["device"] == "cpu" and run["torch_threads"] == 1
            assert (run["episodes"], run["env_steps"], run["gradient_steps"]) == (500, 50_000, 49_000)
            assert not run["test_data_read"] and run["checkpoint_reload_matches_all_validation_episodes"]
            assert cfg["dqn"] == {**proposal_config["dqn"], "learning_rate": candidate["lr"],
                                  "epsilon_decay_env_steps": candidate["decay"]}
            assert cfg["state_features"] == proposal_config["state_features"]
            assert cfg["action_constraint"] == "reserve_minimum_cost_for_remaining_requests"
            if candidate["id"] != "c00":
                assert run["candidate"] == candidate and run["search_plan_sha256"] == digest(root / "search_plan.json")
                assert run["entrypoint_sha256"] == digest(root / "train_candidate.py")
                if candidate["family"] != "text":
                    assert run["feature_provenance_sha256"] == digest(root / "features/provenance.json")
            assert run["reserve_env_sha256"] == digest(root / "reserve_prediction_env.py")
            config_hash, checkpoint_hash = digest(folder / "config.json"), digest(folder / "best.pt")
            assert config_hash == run["config_sha256"] and checkpoint_hash == run["checkpoint_sha256"]
            history = [json.loads(line) for line in (folder / "validation.jsonl").read_bytes().splitlines()]
            assert [item["episode"] for item in history] == list(range(25, 501, 25))
            key = lambda item: (item["mean_reward_per_request"], -item["mean_spent_cost"], -item["episode"])
            best = max(history, key=key)
            assert best["selected"] and best["mean_coverage"] == 1 and len(best["episode_results"]) == 20
            assert all(best[k] == v for k, v in run["best_development_validation"].items())
            selected.append({
                "seed": seed, **run["best_development_validation"],
                "config_sha256": config_hash, "checkpoint_sha256": checkpoint_hash,
                "validation_sha256": digest(folder / "validation.jsonl"),
            })
        scores = [row["mean_reward_per_request"] for row in selected]
        table.append({
            **candidate, "validation_mean": mean(scores), "validation_sample_std": stdev(scores),
            "validation_mean_cost": mean(row["mean_spent_cost"] for row in selected),
            **{f"seed_{i}": score for i, score in zip(plan["seeds"], scores, strict=True)},
        })
        details[candidate["id"]] = selected
    table.sort(key=lambda row: (-row["validation_mean"], row["validation_mean_cost"], row["id"]))
    return table, details

def summarize(groups):
    by_method = defaultdict(list)
    for item in groups:
        by_method[item["method"]].append(item)
    report = []
    for method, runs in by_method.items():
        values = [r["score"] for r in runs]
        report.append({
            "method": method, "groups": len(runs), "score": mean(values),
            "sample_std_across_seeds": stdev(values) if len(values) > 1 else None,
            "mean_cost": mean(r["mean_cost"] for r in runs), "coverage": mean(r["coverage"] for r in runs),
        })
    return sorted(report, key=lambda row: (-row["score"], row["mean_cost"], row["method"]))

# Each prior term uses A's already selected length-rule cost penalty.
GUIDE_WEIGHTS = (0.01, 0.03, 0.06, 0.10, 0.20)

class GuidedDQN:
    def __init__(self, agent, weight, costs, cost_penalty):
        self.agent = agent
        self.weight = weight
        self.costs = costs
        self.penalty = cost_penalty

    def reset(self, seed):
        pass

    def act(self, obs, info, length_probabilities):
        legal = [i for i in range(7) if info["action_mask"][i]]
        if not legal:
            return 7
        q = self.agent.q_values(obs).tolist()
        low, high = min(q[i] for i in legal), max(q[i] for i in legal)
        span = high - low
        return max(legal, key=lambda i: (
            length_probabilities[i] - self.penalty * self.costs[i]
            + (self.weight * (q[i] - low) / span if span > 0 else 0),
            -self.costs[i], -i,
        ))


def tune_guide(winner, details, val, manifest, base, length_penalty):
    from src.dqn_agent import DQNAgent
    from src.multi_model_env import make_policy_info
    from reserve_prediction_env import ReservePredictionRoutingEnv
    from feature_input import apply_feature_family

    family = winner["family"]
    length = read(ROOT / "features/val_length.json")
    features = apply_feature_family(family, val.predictions_by_id, length)
    agents = []
    for row in details[winner["id"]]:
        folder = candidate_dir(winner["id"], row["seed"])
        config = read(folder / "config.json")
        agent = DQNAgent(config, config_sha256=row["config_sha256"], seed=row["seed"], device="cpu")
        agent.load(folder / "best.pt", config)
        agents.append(agent)

    table = []
    for weight in GUIDE_WEIGHTS:
        seed_scores, costs = [], []
        for agent in agents:
            rewards = []
            policy = GuidedDQN(agent, weight, base["costs"], length_penalty)
            for episode in manifest["episodes"]:
                req = [val.records_by_id[sid] for sid in episode["sample_ids"]]
                env = ReservePredictionRoutingEnv(base, req, features)
                obs, info = env.reset()
                for sid in episode["sample_ids"]:
                    action = policy.act(obs, make_policy_info(info), length[sid])
                    assert action != 7 and info["action_mask"][action]
                    obs, _, _, _, info = env.step(action)
                assert env.done and info["remaining_budget"] >= 0
                rewards.append(info["total_reward"])
                costs.append(base["budget"] - info["remaining_budget"])
            seed_scores.append(mean(rewards) / 100)
        table.append({"weight": weight, "source_dqn": winner["id"], "validation_mean": mean(seed_scores),
                      "validation_sample_std": stdev(seed_scores), "validation_mean_cost": mean(costs),
                      **{f"seed_{i}": score for i, score in enumerate(seed_scores)}})
    return sorted(table, key=lambda row: (-row["validation_mean"], row["validation_mean_cost"], row["weight"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("freeze", "test"))
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()

    package, repo = args.package.resolve(), args.repo.resolve()
    sys.path[:0] = [str(package), str(package / "runtime"), str(package / "复习依据")]
    from run_same_machine import verify_package
    from run_validation import predict_observable
    from predicted_policy_reference import PredictedReserveRule
    from src.baselines_multi import load_training_means, make_policy
    from src.dqn_agent import DQNAgent, GreedyDQNPolicy
    from src.evaluate_multi import EPISODE_SEED_STRIDE
    from src.multi_model_env import make_policy_info
    from src.prediction_routing_env import PredictionRoutingEnv
    from src.text_prediction_inputs import load_delivery
    from reserve_prediction_env import ReservePredictionRoutingEnv
    from feature_input import apply_feature_family
    from predictor_io import load_predictor
    import torch

    torch.set_num_threads(1)
    verify_package()
    proposal_config, _, val, validation_manifest, provenance = load_delivery(package / "runtime", package / "delivery")
    plan = read(ROOT / "search_plan.json")
    feature = read(ROOT / "features/provenance.json")
    assert feature["provenance"] == provenance
    for name, expected in feature["files"].items():
        assert digest(ROOT / "features" / name) == expected, name
    old_path = repo / "artifacts/final_run_plan.json"
    old = read(old_path)
    base_file = package / "runtime/config_frozen.json"
    base = read(base_file)
    assert digest(base_file) == old["config_sha256"] == provenance["base_config_sha256"]
    assert old["protocol_manifest_sha256"] == provenance["base_protocol_sha256"]
    mixture_path = repo / old["mixture_weights_path"]
    means_path = repo / "artifacts/protocol/training_means.json"
    rules_path = package / "复习依据/selected_rules.json"
    rules = read(rules_path)
    hashes = {
        "old_plan": digest(old_path), "mixture": digest(mixture_path), "training_means": digest(means_path),
        "rule_config": digest(rules_path), "scoring_code": digest(Path(__file__)),
        "search_plan": digest(ROOT / "search_plan.json"), "feature_provenance": digest(ROOT / "features/provenance.json"),
        "reserve_env": digest(ROOT / "reserve_prediction_env.py"), "predictor_loader": digest(ROOT / "predictor_io.py"),
        "feature_transform": digest(ROOT / "feature_input.py"),
    }
    assert hashes["mixture"] == old["mixture_weights_sha256"]
    assert hashes["training_means"] == old["frozen_file_hashes"]["artifacts/protocol/training_means.json"]
    mixture = read(mixture_path)
    assert mixture["probabilities"] == rules["static_mixture_probabilities"]
    current, details = selection(ROOT, plan, feature, proposal_config, provenance)
    freeze = ROOT / "frozen_selection.json"
    if args.mode == "freeze":
        csv_rows(ROOT / "validation_candidates.csv", current)
        guided = tune_guide(current[0], details, val, validation_manifest, base,
                            rules["selected_lambda"]["length_reserve_rule"])
        csv_rows(ROOT / "validation_guided_candidates.csv", guided)
        save(freeze, {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "FROZEN_ON_VALIDATION_BEFORE_TEST",
            "winner": current[0], "all_candidates": current, "checkpoints": details,
            "guided_candidates": guided, "guided_winner": guided[0],
            "guided_table_sha256": digest(ROOT / "validation_guided_candidates.csv"),
            "validation_preferred_method": ("dqn_reserve_guided" if guided[0]["validation_mean"] >
                                            current[0]["validation_mean"] else "dqn_reserve_tuned"),
            "hashes": hashes, "test_manifest_expected_sha256": old["test_manifest_sha256"],
            "methods": {"old_baselines": base["required_baselines"], "original_dqn": "dqn_v1",
                        "length_rule": rules["selected_lambda"]["length_reserve_rule"],
                        "text_rule": rules["selected_lambda"]["text_reserve_rule"],
                        "original_reserve_candidate": "c00", "tuned_candidate": current[0]["id"]},
        })
        print(json.dumps({"dqn": current, "guided": guided}, indent=2), flush=True)
        return
    frozen = read(freeze)
    assert frozen["status"] == "FROZEN_ON_VALIDATION_BEFORE_TEST" and frozen["hashes"] == hashes
    assert frozen["all_candidates"] == current and frozen["checkpoints"] == details
    assert frozen["winner"] == current[0]
    assert frozen["guided_winner"] == frozen["guided_candidates"][0]
    assert frozen["guided_table_sha256"] == digest(ROOT / "validation_guided_candidates.csv")

    # Access test records only after the fixed selection and its hashes have been checked.
    test_file = repo / "data/test.jsonl"
    test_episodes = repo / old["test_manifest_path"]
    assert digest(test_file) == old["frozen_file_hashes"]["data/test.jsonl"]
    assert digest(test_episodes) == frozen["test_manifest_expected_sha256"]
    test = read(test_episodes)
    records = {r["sample_id"]: r for r in (json.loads(line) for line in test_file.read_bytes().splitlines())}
    sampled = [sid for ep in test["episodes"] for sid in ep["sample_ids"]]
    assert test["split"] == "test" and len(set(sampled)) == len(sampled) == 2000
    assert len(test["episodes"]) == 20 and all(len(ep["sample_ids"]) == 100 for ep in test["episodes"])
    assert len(records) == len(sampled) + test["unused_rows"] and set(sampled) <= records.keys()

    bundle = load_predictor(ROOT / "features/verified_fulltrain.joblib")
    test_obs = [{k: row[k] for k in ("sample_id", "question")} for row in records.values()]
    predictions = predict_observable(bundle, test_obs)
    indexes = {family: {r["sample_id"]: r["predicted_scores"] for r in predictions[family]}
               for family in ("text", "length")}
    indexes["blend"] = apply_feature_family("blend", indexes["text"], indexes["length"])

    means = load_training_means(means_path, base["models"])
    matrix = []
    for method in base["required_baselines"]:
        policy = make_policy(method, base, training_means=means, probabilities=mixture["probabilities"])
        for seed in plan["seeds"] if method in RANDOM else [None]:
            matrix.append((method, seed, None, policy, "base", False))
    for item in old["checkpoints"]:
        path = repo / item["path"]
        assert digest(path) == item["sha256"]
        seed = item["training_seed"]
        agent = DQNAgent(base, config_sha256=old["config_sha256"], seed=seed, device="cpu")
        agent.load(path, base)
        matrix.append(("dqn_v1", None, seed, GreedyDQNPolicy(agent), "base", False))
    for family in ("text", "length"):
        name = f"{family}_reserve_rule"
        matrix.append((name, None, None, PredictedReserveRule(base["costs"], frozen["methods"][f"{family}_rule"]),
                       family, False))
    winner = frozen["winner"]
    compared = [("dqn_reserve_tuned", winner["id"], winner["family"])]
    if winner["id"] != "c00":
        compared.append(("dqn_reserve_original", "c00", "text"))
    for method, candidate, family in compared:
        for item in frozen["checkpoints"][candidate]:
            seed = item["seed"]
            folder = candidate_dir(candidate, seed)
            cfg = read(folder / "config.json")
            agent = DQNAgent(cfg, config_sha256=item["config_sha256"], seed=seed, device="cpu")
            agent.load(folder / "best.pt", cfg)
            matrix.append((method, None, seed, GreedyDQNPolicy(agent), family, True))
            if method == "dqn_reserve_tuned":
                guided = GuidedDQN(agent, frozen["guided_winner"]["weight"], base["costs"],
                                   frozen["methods"]["length_rule"])
                matrix.append(("dqn_reserve_guided", None, seed, guided, family, True))

    result_dir = ROOT / "test"
    result_dir.mkdir(exist_ok=False)
    save(result_dir / "predictions.json", indexes)
    rows, groups = [], []
    step_count = 0
    with (result_dir / "steps.jsonl").open("x", encoding="utf-8") as steps:
        for run_id, (method, policy_seed, training_seed, policy, family, reserve) in enumerate(matrix):
            run_rows = []
            for index, episode in enumerate(test["episodes"]):
                req = [records[sid] for sid in episode["sample_ids"]]
                if reserve:
                    env = ReservePredictionRoutingEnv(proposal_config, req, indexes[family])
                else:
                    values = indexes["text" if family == "base" else family]
                    env = PredictionRoutingEnv(req, base["models"], base["costs"], base["budget"], values)
                policy.reset((policy_seed or 0) * EPISODE_SEED_STRIDE + index)
                obs, info = env.reset()
                for position in range(100):
                    step_obs = obs[:3] if family == "base" else obs
                    public = make_policy_info(info)
                    if method == "dqn_reserve_guided":
                        action = policy.act(step_obs, public, indexes["length"][req[position]["sample_id"]])
                    else:
                        action = policy.act(step_obs, public)
                    assert type(action) is int and 0 <= action <= 7 and public["action_mask"][action]
                    obs, _, done, truncated, info = env.step(action)
                    assert done == (position == 99) and not truncated
                    steps.write(json.dumps({"run_id": run_id, "episode_id": episode["episode_id"], **env.ledger[-1]}) + "\n")
                    step_count += 1
                counts = Counter(s["action_index"] for s in env.ledger)
                total = sum(s["cost"] for s in env.ledger)
                assert total + info["remaining_budget"] == base["budget"] and total <= base["budget"]
                if reserve:
                    assert counts[7] == 0
                run_rows.append({
                    "run_id": run_id, "method": method, "policy_seed": policy_seed,
                    "training_seed": training_seed, "episode_id": episode["episode_id"],
                    "reward": info["total_reward"], "score": info["total_reward"] / 100,
                    "cost": total, "coverage": (100 - counts[7]) / 100,
                    **{f"action_{i}_count": counts[i] for i in range(8)},
                })
            rows.extend(run_rows)
            groups.append({
                "run_id": run_id, "method": method, "policy_seed": policy_seed, "training_seed": training_seed,
                "score": mean(row["reward"] for row in run_rows) / 100,
                "mean_cost": mean(row["cost"] for row in run_rows), "coverage": mean(row["coverage"] for row in run_rows),
            })
    expected = 31 if winner["id"] != "c00" else 28
    assert len(groups) == expected and len(rows) == 20 * expected and step_count == 2000 * expected
    ranking = summarize(groups)
    csv_rows(result_dir / "episodes.csv", rows)
    csv_rows(result_dir / "methods.csv", ranking)
    save(result_dir / "run.json", {
        "status": "EXPLORATORY_REUSED_TEST", "selection_sha256": digest(freeze),
        "test_manifest_sha256": digest(test_episodes), "test_prediction_sha256": digest(result_dir / "predictions.json"),
        "groups": groups, "methods": ranking, "episode_rows": len(rows), "step_rows": step_count,
    })
    print(json.dumps(ranking, indent=2), flush=True)

if __name__ == "__main__":
    main()

