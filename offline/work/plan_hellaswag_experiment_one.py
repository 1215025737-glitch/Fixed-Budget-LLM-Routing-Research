import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from score_hellaswag_replay import compare, compare_differences, contrast_coefficients, episode_scores, load_rows, required_pairs


def read_json(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Replay:
    def __init__(self, project, plan):
        self.archive = next((project / "work/github_final_archive_20261118").iterdir())
        runtime = self.archive / "input_bundle/runtime"
        self.tuned = self.archive / "text_routing_tuned_test"
        sys.path[:0] = [str(runtime), str(runtime / "src"), str(self.tuned), str(self.archive / "input_bundle/复习依据")]
        import torch
        from predictor_io import load_predictor
        from predicted_policy_reference import PredictedReserveRule
        from run_validation import predict_observable
        from src.dqn_agent import DQNAgent
        from src.multi_model_env import make_policy_info
        from src.prediction_routing_env import PredictionRoutingEnv
        from reserve_prediction_env import ReservePredictionRoutingEnv

        torch.set_num_threads(1)
        self.torch_version = torch.__version__
        self.rule_env = PredictionRoutingEnv
        self.dqn_env = ReservePredictionRoutingEnv
        self.make_policy_info = make_policy_info
        self.context = read_json(runtime / "config_frozen.json")
        self.models = self.context["models"]
        self.budget = self.context["budget"]
        self.costs = self.context["costs"]
        assert self.models == plan["replay"]["models_in_action_order"]
        assert self.costs == plan["replay"]["simulated_costs_in_action_order"] and self.budget == plan["replay"]["budget"]
        artifact = self.tuned / "features/verified_fulltrain.joblib"
        self.predictor_hash = digest(artifact.read_bytes())
        assert self.predictor_hash == read_json(self.tuned / "features/provenance.json")["files"][artifact.name]
        self.predictor = load_predictor(artifact)
        self.predict_observable = predict_observable
        assert self.predictor["models"] == self.models
        settings = plan["policies"]
        classroom_lambda = settings["classroom_report"]["lambda_length"]
        assert classroom_lambda == read_json(self.tuned / "frozen_selection.json")["methods"]["length_rule"]
        self.methods = [
            ("classroom_length_rule", None, PredictedReserveRule(self.costs, classroom_lambda)),
            ("updated_length_rule", None, PredictedReserveRule(self.costs, settings["after_report"]["lambda"]["length"])),
        ]
        for group, method, gamma in (("classroom_report", "classroom_dqn", 1), ("after_report", "updated_dqn", 0.99)):
            for checkpoint in settings["checkpoint_sets"][group]:
                path = project / checkpoint["path_relative_to_original_project"]
                assert digest(path.read_bytes()) == checkpoint["sha256"]
                config_path = path.with_name("config.json")
                config = read_json(config_path)
                assert config["budget"] == self.budget and config["dqn"]["gamma"] == gamma
                seed = checkpoint["seed"]
                agent = DQNAgent(config, config_sha256=digest(config_path.read_bytes()), seed=seed, device="cpu")
                agent.load(path, config)
                self.methods.append((method, seed, agent))

    def predict(self, records):
        visible = [{"sample_id": row["sample_id"], "question": row["question"]} for row in records]
        values = self.predict_observable(self.predictor, visible)
        return {family: {row["sample_id"]: row["predicted_scores"] for row in values[family]} for family in ("text", "length")}

    def actions(self, records, episodes, features, env_only_score):
        # The archived environment requires a score map. Every replay below uses a
        # constant and exports actions/cost only. Observed rewards are joined later.
        placeholder = dict.fromkeys(self.models, env_only_score)
        by_id = {row["sample_id"]: {"sample_id": row["sample_id"], "question": row["question"], "scores": placeholder} for row in records}
        assert len(by_id) == len(records)
        actions = []
        for method, seed, policy in self.methods:
            for episode in episodes:
                req = [by_id[sid] for sid in episode["sample_ids"]]
                if seed is None:
                    env = self.rule_env(req, self.models, self.costs, self.budget, features["length"])
                else:
                    env = self.dqn_env(policy.config, req, features["text"])
                obs, info = env.reset()
                while not env.done:
                    if seed is None:
                        index = policy.act(obs, self.make_policy_info(info))
                    else:
                        index = policy.act(obs, info["action_mask"], epsilon=0.0)
                    obs, _, _, _, info = env.step(index)
                assert len(env.ledger) == len(req)
                assert sum(row["cost"] for row in env.ledger) + info["remaining_budget"] == self.budget
                for i, row in enumerate(env.ledger):
                    actions.append({"method": method, "seed": seed, "episode_id": episode["episode_id"], "position": i,
                                    "sample_id": row["sample_id"], "model_id": row["model_id"], "cost": row["cost"]})
        return actions

    def verify_history(self, project):
        repo = self.archive / "v5_reference"
        plan = read_json(repo / "artifacts/final_run_plan.json")
        history_path = repo / "data/test.jsonl"
        episode_path = repo / plan["test_manifest_path"]
        assert digest(history_path.read_bytes()) == plan["frozen_file_hashes"]["data/test.jsonl"]
        assert digest(episode_path.read_bytes()) == plan["test_manifest_sha256"]
        records = load_rows(history_path.read_bytes())
        episodes = read_json(episode_path)["episodes"]
        archived = read_json(self.tuned / "recorded_test/predictions.json")
        prediction = self.predict(records)
        max_difference = max(abs(a - b) for family, predictions in prediction.items() for sid, values in predictions.items()
                             for a, b in zip(values, archived[family][sid], strict=True))
        assert max_difference < 1e-6, max_difference
        actions = self.actions(records, episodes, prediction, 0)
        scores = {row["sample_id"]: row["scores"] for row in records}
        actual = episode_scores(actions, scores)
        expected = {}
        with (self.tuned / "recorded_test/episodes.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["method"] == "dqn_reserve_tuned":
                    expected["classroom_dqn", int(row["training_seed"]), row["episode_id"]] = float(row["score"])
                elif row["method"] == "length_reserve_rule":
                    expected["classroom_length_rule", None, row["episode_id"]] = float(row["score"])
        after = project / "outputs/预算300_gamma099_严格从头重训17策略比较/test_episode_results.csv"
        with after.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["method"] == "dqn_reserve":
                    expected["updated_dqn", int(row["seed"]), row["episode_id"]] = float(row["score"])
                elif row["method"] == "length_reserve_rule":
                    expected["updated_length_rule", None, row["episode_id"]] = float(row["score"])
        assert actual.keys() == expected.keys() and len(actual) == 160
        differences = {key: actual[key] - expected[key] for key in actual if abs(actual[key] - expected[key]) > 1e-10}
        assert not differences, f"Historical episodes differed: {differences}"
        full = compare(actions, scores)
        reduced_scores = defaultdict(dict)
        for _, sid, model in contrast_coefficients(actions):
            reduced_scores[sid][model] = scores[sid][model]
        reduced = compare_differences(actions, reduced_scores)
        for key in ("primary_change_in_gap_to_length_rule", "secondary_change_in_pure_dqn"):
            assert abs(full[key]["difference_pp"] - reduced[key]["difference_pp"]) < 1e-10
            for a, b in zip(full[key]["paired_95_percent_bootstrap_interval_pp"], reduced[key]["paired_95_percent_bootstrap_interval_pp"], strict=True):
                assert abs(a - b) < 1e-10
        return {"archived_episode_scores_exactly_matched": len(actual), "maximum_absolute_prediction_difference": max_difference,
                "historical_comparison": full, "reduced_scoring_reproduces_full_contrasts": True}


def json_lines(records):
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records).encode("utf-8")


def scoring_requests(records, models, pairs):
    needed = defaultdict(set)
    for sid, model in pairs:
        needed[sid].add(model)
    requests = [{"sample_id": row["sample_id"], "question": row["question"], "models_to_score": [model for model in models if model in needed[row["sample_id"]]]}
                for row in records if needed[row["sample_id"]]]
    per_model = {model: sum(model in item["models_to_score"] for item in requests) for model in models}
    return requests, per_model


def main():
    project = Path(sys.argv[1])
    output = Path.cwd() / "outputs"
    bundle = next(output.glob("HellaSwag_3000_*.zip"))
    bundle_hash = digest(bundle.read_bytes())
    with ZipFile(bundle) as source:
        plan = json.loads(source.read("experiment_manifest.json"))
        assert all(digest(source.read(name)) == sha for name, sha in plan["files_sha256"].items())
        records = load_rows(source.read("questions.jsonl"))
        episodes = json.loads(source.read("episode_manifest.json"))["episodes"]
    replay = Replay(project, plan)
    history = replay.verify_history(project)
    print(f"Historical control: {history['archived_episode_scores_exactly_matched']} episode scores match the published results.", flush=True)
    features = replay.predict(records)
    actions = replay.actions(records, episodes, features, 0)
    assert actions == replay.actions(records, episodes, features, 1), "Decision path depended on the unseen scores"
    assert len(actions) == len(records) * 8
    requests, per_model = scoring_requests(records, replay.models, required_pairs(actions))
    reduced, reduced_per_model = scoring_requests(records, replay.models, {(sid, model) for _, sid, model in contrast_coefficients(actions)})
    contents = {"planned_actions.jsonl": json_lines(actions), "scoring_requests.jsonl": json_lines(requests),
                "scoring_requests_differences_only.jsonl": json_lines(reduced),
                "score_hellaswag_replay.py": Path(__file__).with_name("score_hellaswag_replay.py").read_bytes()}
    summary = {"status": "四条策略的选模轨迹已锁定，等待可核验模型评分", "input_question_package_sha256": bundle_hash,
               "predictor_sha256": replay.predictor_hash, "pytorch_version": replay.torch_version, "episodes": len(episodes),
               "questions": len(records), "action_count": len(actions), "unique_question_model_pairs_needed": sum(per_model.values()),
               "all_seven_question_model_pairs": len(records) * len(replay.models), "required_scores_by_model": per_model,
               "unique_question_model_pairs_for_differences_only": sum(reduced_per_model.values()), "required_scores_by_model_for_differences_only": reduced_per_model,
               "question_counts_by_number_of_models_needed": dict(Counter(len(row["models_to_score"]) for row in requests)),
               "replay_action_independence_check": "Identical choices and spending with all-zero and all-one environment placeholder inputs; no placeholder accuracy stored.",
               "scoring_input": 'JSONL records {"sample_id": "...", "scores": {"original_model_id": 0 or 1}}. Include every required pair. The questions package contains the original answer key.',
               "historical_verification": history, "files_sha256": {name: digest(data) for name, data in contents.items()}}
    contents["replay_manifest.json"] = (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    target = output / "HellaSwag_实验一_冻结回放及评分清单.zip"
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=7) as out:
        for name, data in contents.items():
            out.writestr(name, data)
    with ZipFile(target) as checked:
        assert checked.testzip() is None and all(checked.read(name) == data for name, data in contents.items())
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
