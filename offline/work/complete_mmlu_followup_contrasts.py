import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from plan_hellaswag_experiment_one import Replay, digest, json_lines, read_json
from score_hellaswag_replay import episode_scores, index_scores, load_rows, missing_pairs


def by_episode(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["method"]][row["episode_id"]].append(row["accuracy"])
    for method, episodes in grouped.items():
        assert len(episodes) == 30
        assert all(len(values) == (1 if method.endswith("_rule") else 3) for values in episodes.values())
    return {method: {e: 100 * mean(v) for e, v in episodes.items()} for method, episodes in grouped.items()}


def contrast(before, after):
    assert list(before) == list(after) and len(before) == 30
    differences = [after[e] - val for e, val in before.items()]
    rng = random.Random(1337)
    draws = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(20_000))
    return {"before_percent_or_pp": mean(before.values()), "after_percent_or_pp": mean(after.values()),
            "change_pp": mean(differences), "95_percent_paired_interval_pp": [draws[500], draws[19499]],
            "98_75_percent_paired_interval_pp": [draws[125], draws[19874]],
            "wins_ties_losses": [sum(v > 1e-9 for v in differences), sum(abs(v) <= 1e-9 for v in differences), sum(v < -1e-9 for v in differences)]}


def hybrid_gain(accuracies, version, family):
    mixed = accuracies[f"{version}_{family}_hybrid"]
    pure = accuracies[f"{version}_{family}_rule"]
    assert mixed.keys() == pure.keys()
    return {episode: accuracy-pure[episode] for episode,accuracy in mixed.items()}


def load_gamma_checkpoints(replay, project, original):
    from src.dqn_agent import DQNAgent

    mechanisms = []
    parameters_except_gamma = {}
    for label, gamma in (("controlled_gamma_1", 1.0), ("controlled_gamma_099", 0.99)):
        for item in original["policies"]["checkpoint_sets"][label]:
            path = project / item["path_relative_to_original_project"]
            config_path = path.with_name("config.json")
            config = read_json(config_path)
            seed = item["seed"]
            assert digest(path.read_bytes()) == item["sha256"]
            assert config["dqn"]["gamma"] == gamma and config["budget"] == replay.budget
            settings = {k:v for k,v in config.items() if k not in ("notes", "scope", "status", "version", "dqn")}
            settings["dqn"] = {k:v for k,v in config["dqn"].items() if k != "gamma"}
            assert parameters_except_gamma.setdefault(seed,settings) == settings
            run = read_json(path.with_name("run.json"))
            assert (run["episodes"],run["env_steps"],run["gradient_steps"]) == (500,50000,49000)
            agent = DQNAgent(config, config_sha256=digest(config_path.read_bytes()), seed=seed, device="cpu")
            agent.load(path, config)
            mechanisms.append((label, seed, agent))
    assert len(mechanisms) == 6
    replay.methods = mechanisms


def verify_gamma_validation(replay, project):
    from src.text_prediction_inputs import load_delivery

    runtime = replay.archive / "input_bundle/runtime"
    _, _, val, protocol, _ = load_delivery(runtime, replay.archive / "input_bundle/delivery")
    examples = list(val.records_by_id.values())
    actions = replay.actions(examples, protocol["episodes"], {"text": val.predictions_by_id}, 0)
    actual = episode_scores(actions, {item["sample_id"]: item["scores"] for item in examples})
    path = project / "outputs/十维DQN_折扣因子对照/validation_episodes.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        expected = {(label, int(row["seed"]), row["episode_id"]): float(row["correct"]) / 100
                    for row in csv.DictReader(f) if row["budget"] == "300"
                    for label, gamma in (("controlled_gamma_1", 1.0), ("controlled_gamma_099", 0.99)) if float(row["gamma"]) == gamma}
    assert actual.keys() == expected.keys() and len(actual) == 120
    assert all(abs(actual[key]-score) < 1e-10 for key, score in expected.items())
    return len(actual)


def main():
    project = Path(sys.argv[1])
    outputs = Path("outputs")
    mmlu_path = outputs / "RouterBench_MMLU_3000跨任务复核结果.zip"
    with ZipFile(mmlu_path) as src:
        protocol_bytes = src.read("frozen_protocol.json")
        protocol = json.loads(protocol_bytes)
        previous_pure_rows = load_rows(src.read("episode_scores.jsonl"))
    hybrid_path = outputs / "RouterBench_MMLU_混合规则复核结果.zip"
    with ZipFile(hybrid_path) as src:
        assert json.loads(src.read("mmlu_frozen_protocol.json")) == protocol
        assert json.loads(src.read("results.json"))["candidate_data_sha256"] == protocol["candidate_data_sha256"]
        hybrid_rows = load_rows(src.read("episode_scores.jsonl"))
    assert len(hybrid_rows) == 480
    hybrid = by_episode(hybrid_rows)
    results = {
        "length_hybrid_before_vs_after": contrast(hybrid["classroom_length_hybrid"], hybrid["updated_length_hybrid"]),
        **{f"{family}_change_in_added_dqn_gain": contrast(hybrid_gain(hybrid,"classroom",family), hybrid_gain(hybrid,"updated",family))
           for family in ("length", "text")},
    }
    print("Computed all three hybrid contrasts from the original per-episode records", flush=True)
    with ZipFile(outputs / "RouterBench_MMLU_3000候选题及七模型评分.zip") as src:
        questions = src.read("questions_scored.jsonl")
    assert digest(questions) == protocol["candidate_data_sha256"]
    records = load_rows(questions)
    scores = index_scores(records)
    assert len(scores) == 3000 and all(set(v) == set(protocol["model_order"]) for v in scores.values())
    with ZipFile(next(outputs.glob("HellaSwag_3000_*.zip"))) as src:
        original_bytes = src.read("experiment_manifest.json")
    assert digest(original_bytes) == protocol["original_frozen_policy_manifest_sha256"]
    original = json.loads(original_bytes)
    replay = Replay(project, original)
    load_gamma_checkpoints(replay, project, original)
    verified = verify_gamma_validation(replay, project)
    print(f"Verified both controlled gamma sets against {verified} archived validation outcomes", flush=True)
    actions = replay.actions(records, protocol["episodes"], replay.predict(records), 0)
    assert len(actions) == 18000 and not missing_pairs(actions,scores)
    measured = episode_scores(actions,scores)
    previous = {(r["seed"],r["episode_id"]):r["accuracy"] for r in previous_pure_rows if r["method"] == "updated_dqn"}
    assert len(measured) == 180 and len(previous) == 90
    assert all(abs(accuracy-previous[seed,episode]) < 1e-10 for (method,seed,episode),accuracy in measured.items() if method == "controlled_gamma_099")
    gamma_rows = [{"method":method,"seed":seed,"episode_id":episode,"accuracy":accuracy} for (method,seed,episode),accuracy in measured.items()]
    gamma = by_episode(gamma_rows)
    results["gamma_1_vs_gamma_099"] = contrast(gamma["controlled_gamma_1"],gamma["controlled_gamma_099"])
    report = {"dataset":protocol["dataset"], "questions":3000, "episodes":30, "budget":300,
              "comparisons":results,
              "gamma_checkpoint_records": {name:original["policies"]["checkpoint_sets"][name] for name in ("controlled_gamma_1","controlled_gamma_099")},
              "controlled_validation_episodes_exactly_reproduced":verified,
              "hybrid_archive_sha256":digest(hybrid_path.read_bytes()), "pure_archive_sha256":digest(mmlu_path.read_bytes()),
              "method":"Paired bootstrap by 100-question episode, averaged across three frozen DQN seeds. 20,000 draws, fixed configurations. The 98.75% intervals are a Bonferroni sensitivity check across the four contrasts. The MMLU sample was previously used for the original replay and these are supplementary analyses.",
              "length_hybrid_note":"The classroom length hybrid used text probabilities inside Q. The updated archived implementation used length probabilities inside Q. This comparison is between the two archived configurations."}
    entries = {"results.json":(json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode(),
               "controlled_gamma_episode_scores.jsonl":json_lines(gamma_rows),
               "hybrid_episode_scores.jsonl":json_lines(hybrid_rows), "frozen_protocol.json":protocol_bytes}
    target = outputs / "RouterBench_MMLU_三项补充对照结果.zip"
    with ZipFile(target,"w",ZIP_DEFLATED,compresslevel=7) as out:
        for name,data in entries.items(): out.writestr(name,data)
    with ZipFile(target) as result:
        assert result.testzip() is None and all(result.read(name)==data for name,data in entries.items())
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
