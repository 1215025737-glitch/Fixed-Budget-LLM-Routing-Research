"""Validation selection and supplementary reused-test evaluation of text-guided DQN."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
from statistics import mean, stdev
import sys


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("freeze", "test"))
parser.add_argument("--bundle", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
bundle, output = args.bundle.resolve(), args.output.resolve()
package = bundle / "input_bundle"
source = bundle / "text_routing_tuned_test"
sys.path[:0] = [str(source), str(package), str(package / "runtime"), str(package / "复习依据")]

from score_search import GuidedDQN, GUIDE_WEIGHTS
from reserve_prediction_env import ReservePredictionRoutingEnv
from src.dqn_agent import DQNAgent
from src.multi_model_env import make_policy_info
from src.text_prediction_inputs import load_delivery
import torch

torch.set_num_threads(1)
original_manifest = read(bundle / "handoff_manifest.json")
for name, expected in original_manifest["files"].items():
    if sha(bundle / name) != expected:
        raise ValueError(f"B source changed: {name}")
config, _, validation, validation_manifest, provenance = load_delivery(
    package / "runtime", package / "delivery")
original_selection = read(source / "frozen_selection.json")
assert original_selection["winner"]["id"] == "c00"
assert original_selection["winner"]["family"] == "text"
penalty = read(package / "复习依据/selected_rules.json")["selected_lambda"]["text_reserve_rule"]
agents = []
checkpoint_hashes = []
for row in original_selection["checkpoints"]["c00"]:
    folder = bundle / "text_routing_reserve_dev/runs" / f"seed_{row['seed']}"
    cfg = read(folder / "config.json")
    assert sha(folder / "best.pt") == row["checkpoint_sha256"]
    assert sha(folder / "config.json") == row["config_sha256"]
    agent = DQNAgent(cfg, config_sha256=row["config_sha256"], seed=row["seed"], device="cpu")
    agent.load(folder / "best.pt", cfg)
    agents.append((row["seed"], agent))
    checkpoint_hashes.append(row["checkpoint_sha256"])

environment = {
    "python": sys.version, "python_executable": sys.executable,
    "torch": str(torch.__version__), "device": "cpu", "torch_threads": torch.get_num_threads(),
    **{name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")},
}
hashes = {
    "entrypoint": sha(Path(__file__)), "B_manifest": sha(bundle / "handoff_manifest.json"),
    "B_frozen_selection": sha(source / "frozen_selection.json"),
    "checkpoints": checkpoint_hashes, "validation_inputs": provenance,
}


def evaluate(weight, records, predictions, manifest, trace=None):
    episodes, seeds = [], []
    for seed, agent in agents:
        policy = GuidedDQN(agent, weight, config["costs"], penalty)
        seed_episodes = []
        for episode in manifest["episodes"]:
            ids = episode["sample_ids"]
            rows = [records[sample_id] for sample_id in ids]
            env = ReservePredictionRoutingEnv(config, rows, predictions)
            obs, info = env.reset()
            for sample_id in ids:
                action = policy.act(obs, make_policy_info(info), predictions[sample_id])
                assert action != 7 and info["action_mask"][action]
                obs, _, done, truncated, info = env.step(action)
                assert not truncated
                if trace is not None:
                    trace.write(json.dumps({"seed": seed, "episode_id": episode["episode_id"],
                                            **env.ledger[-1]}, allow_nan=False) + "\n")
            cost = sum(row["cost"] for row in env.ledger)
            assert done and cost + info["remaining_budget"] == config["budget"]
            assert cost <= config["budget"] and len(env.ledger) == len(ids) == 100
            assert sum(row["reward"] for row in env.ledger) == info["total_reward"]
            result = {"seed": seed, "episode_id": episode["episode_id"],
                      "score": info["total_reward"] / len(ids), "cost": cost, "coverage": 1.0}
            seed_episodes.append(result)
        seeds.append({"seed": seed, "score": mean(row["score"] for row in seed_episodes),
                      "mean_cost": mean(row["cost"] for row in seed_episodes), "coverage": 1.0})
        episodes.extend(seed_episodes)
    return {"weight": weight, "score": mean(row["score"] for row in seeds),
            "sample_std_across_seeds": stdev(row["score"] for row in seeds),
            "mean_cost": mean(row["mean_cost"] for row in seeds), "coverage": 1.0,
            "seeds": seeds, "episodes": episodes}


freeze_path = output / "frozen_text_guided_selection.json"
if args.mode == "freeze":
    output.mkdir(exist_ok=False)
    baseline = evaluate(0.0, validation.records_by_id, validation.predictions_by_id, validation_manifest)
    assert abs(baseline["score"] - 0.6345) < 1e-12
    candidates = []
    for weight in GUIDE_WEIGHTS:
        result = evaluate(weight, validation.records_by_id, validation.predictions_by_id, validation_manifest)
        candidates.append(result)
        print(json.dumps({key: result[key] for key in ("weight", "score", "mean_cost")}), flush=True)
    candidates.sort(key=lambda row: (-row["score"], row["mean_cost"], row["weight"]))
    save(freeze_path, {
        "scope": "supplementary_text_budget_rule_plus_existing_c00_DQN",
        "timestamp": datetime.now(timezone.utc).isoformat(), "environment": environment,
        "formula": "text_prediction - cost_penalty * cost + weight * legal_minmax_Q",
        "cost_penalty": penalty, "candidate_weights": list(GUIDE_WEIGHTS),
        "hashes": hashes, "selection_rule": "validation score, then lower cost, then smaller Q weight",
        "validation_text_rule_baseline": baseline, "candidates": candidates, "winner": candidates[0],
    })
    print("Frozen Q weight:", candidates[0]["weight"], flush=True)
else:
    frozen = read(freeze_path)
    assert frozen["hashes"] == hashes and frozen["cost_penalty"] == penalty
    assert frozen["environment"] == environment
    assert frozen["candidate_weights"] == list(GUIDE_WEIGHTS)
    from run_validation import predict_observable
    from predictor_io import load_predictor
    repo = bundle / "v5_reference"
    plan = read(repo / "artifacts/final_run_plan.json")
    test_file = repo / "data/test.jsonl"
    manifest_file = repo / plan["test_manifest_path"]
    assert sha(test_file) == plan["frozen_file_hashes"]["data/test.jsonl"]
    assert sha(manifest_file) == plan["test_manifest_sha256"]
    manifest = read(manifest_file)
    records = {row["sample_id"]: row for row in map(json.loads, test_file.read_bytes().splitlines())}
    ids = [sample_id for episode in manifest["episodes"] for sample_id in episode["sample_ids"]]
    assert len(set(ids)) == len(ids) == 2000 and len(manifest["episodes"]) == 20
    predictor = load_predictor(source / "features/verified_fulltrain.joblib")
    generated = predict_observable(predictor, [{"sample_id": row["sample_id"], "question": row["question"]}
                                              for row in records.values()])
    predictions = {row["sample_id"]: row["predicted_scores"] for row in generated["text"]}
    assert predictions == read(source / "recorded_test/predictions.json")["text"]
    with (output / "test_steps.jsonl").open("x", encoding="utf-8") as trace:
        result = evaluate(frozen["winner"]["weight"], records, predictions, manifest, trace)
    comparisons = []
    for row in read(source / "recorded_test/run.json")["methods"]:
        if row["method"] in ("dqn_reserve_guided", "text_reserve_rule", "length_reserve_rule", "dqn_reserve_tuned"):
            comparisons.append({**row, "new_method_score_minus_this": result["score"] - row["score"]})
    save(output / "test_summary.json", {
        "status": "SUPPLEMENTARY_EXPLORATORY_REUSED_TEST", "environment": environment,
        "selection_sha256": sha(freeze_path), "test_manifest_sha256": sha(manifest_file),
        "method": "text_reserve_guided_DQN", "result": result,
        "comparisons_with_B_recorded_results": comparisons, "step_rows": 6000,
    })
    print(json.dumps({"result": {key: value for key, value in result.items() if key != "episodes"},
                      "comparisons": comparisons}, ensure_ascii=False, indent=2), flush=True)
