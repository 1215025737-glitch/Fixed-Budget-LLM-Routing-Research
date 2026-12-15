import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from plan_hellaswag_experiment_one import Replay, digest, json_lines, read_json
from score_hellaswag_replay import episode_scores, index_scores, load_rows


VERSIONS = ("classroom", "updated")
FAMILIES = ("length", "text")


def checks_and_policies(replay, project, original):
    from predicted_policy_reference import PredictedReserveRule
    from score_search import GuidedDQN

    frozen = original["policies"]
    old = frozen["classroom_report"]
    new = frozen["after_report"]
    archived = read_json(replay.tuned / "frozen_selection.json")
    archived_text = read_json(replay.archive / "text_guided_supplement/recorded_B/frozen_text_guided_selection.json")
    selected = read_json(project / "outputs/预算300_gamma099_严格从头重训17策略比较/summary.json")
    assert old["alpha_length"] == archived["guided_winner"]["weight"]
    assert old["alpha_text"] == archived_text["winner"]["weight"]
    assert old["lambda_text"] == archived_text["cost_penalty"] == archived["methods"]["text_rule"]
    assert old["lambda_length"] == archived["methods"]["length_rule"]
    assert new["alpha"] == selected["selected_mixture_alphas"] and new["lambda"] == selected["selected_rule_lambdas"]
    rules, hybrids, zeroes = [], [], []
    for version in VERSIONS:
        agents = [(seed, agent) for name, seed, agent in replay.methods if name == version + "_dqn"]
        for family in FAMILIES:
            weight = old[f"alpha_{family}"] if version == "classroom" else new["alpha"][family]
            penalty = old[f"lambda_{family}"] if version == "classroom" else new["lambda"][family]
            base = version + "_" + family
            rules.append((base + "_rule", family, None, None, PredictedReserveRule(replay.costs, penalty)))
            for seed, agent in agents:
                hybrids.append((base + "_hybrid", family, seed, agent.config, GuidedDQN(agent, weight, replay.costs, penalty)))
            first_agent = agents[0][1]
            zeroes.append((base + "_zero", family, None, first_agent.config, GuidedDQN(first_agent, 0.0, replay.costs, penalty)))
    return rules + hybrids, zeroes


def trace(replay, records, episodes, features, methods):
    placeholder = dict.fromkeys(replay.models, 0)
    observed = {r["sample_id"]: {"sample_id": r["sample_id"], "question": r["question"], "scores": placeholder} for r in records}
    output = []
    for method, family, seed, config, policy in methods:
        for episode in episodes:
            ids = episode["sample_ids"]
            rows = [observed[sid] for sid in ids]
            if config is None:
                env = replay.rule_env(rows, replay.models, replay.costs, replay.budget, features[family])
            else:
                # The archived post-report length hybrid fed length predictions to
                # the Q network at test time. The classroom hybrid fed text predictions.
                q_family = "length" if method.startswith("updated_length_") else "text"
                env = replay.dqn_env(config, rows, features[q_family])
            obs, info = env.reset()
            for sid in ids:
                public = replay.make_policy_info(info)
                if config is None:
                    action = policy.act(obs, public)
                else:
                    action = policy.act(obs, public, features[family][sid])
                obs, _, _, _, info = env.step(action)
            assert env.done and len(env.ledger) == 100
            assert sum(step["cost"] for step in env.ledger) + info["remaining_budget"] == replay.budget
            for step in env.ledger:
                output.append({"method": method, "seed": seed, "episode_id": episode["episode_id"],
                               "sample_id": step["sample_id"], "model_id": step["model_id"], "cost": step["cost"]})
    return output


def check_historical(replay, project, methods):
    repo = replay.archive / "v5_reference"
    test_plan = read_json(repo / "artifacts/final_run_plan.json")
    path = repo / "data/test.jsonl"
    assert digest(path.read_bytes()) == test_plan["frozen_file_hashes"]["data/test.jsonl"]
    episodes = read_json(repo / test_plan["test_manifest_path"])["episodes"]
    predictions = read_json(replay.tuned / "recorded_test/predictions.json")
    records = load_rows(path.read_bytes())
    events = trace(replay, records, episodes, predictions, methods)
    expected = {}
    archived_names = {"length_reserve_rule": "length_rule", "text_reserve_rule": "text_rule", "dqn_reserve_guided": "length_hybrid"}
    with (replay.tuned / "recorded_test/episodes.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] in archived_names:
                seed = int(row["training_seed"]) if row["training_seed"] else None
                expected["classroom_"+archived_names[row["method"]], seed, row["episode_id"]] = float(row["score"])
    old_text = replay.archive / "text_guided_supplement/recorded_B/test_steps.jsonl"
    by_episode = defaultdict(float)
    for row in load_rows(old_text.read_bytes()):
        key = "classroom_text_hybrid", int(row["seed"]), row["episode_id"]
        by_episode[key] += row["reward"] / 100
    expected.update(by_episode)
    updated_names = {"length_reserve_rule": "length_rule", "text_reserve_rule": "text_rule",
                     "length_reserve_dqn": "length_hybrid", "text_reserve_dqn": "text_hybrid"}
    with (project / "outputs/预算300_gamma099_严格从头重训17策略比较/test_episode_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] in updated_names:
                seed = int(row["seed"]) if row["seed"] else None
                expected["updated_"+updated_names[row["method"]], seed, row["episode_id"]] = float(row["score"])
    actual = episode_scores(events, {r["sample_id"]: r["scores"] for r in records})
    assert actual.keys() == expected.keys() and len(actual) == 320
    mismatches = [(key, score, expected[key]) for key, score in actual.items() if abs(score - expected[key]) >= 1e-10]
    if mismatches:
        raise ValueError(f"Archived episode mismatches by method: "
                         f"{dict(Counter(key[0] for key, _, _ in mismatches))}. "
                         f"Examples: {mismatches[:8]}")
    return len(actual)


def contrast(accuracies, left, right):
    episodes = accuracies[left]
    assert episodes.keys() == accuracies[right].keys() and len(episodes) == 30
    diffs = [100 * (episodes[e] - accuracies[right][e]) for e in episodes]
    rng = random.Random(1337)
    draws = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(20_000))
    return {"hybrid": left, "rule": right, "difference_pp": mean(diffs),
            "95_percent_paired_interval_pp": [draws[500], draws[19499]],
            "98_75_percent_paired_interval_pp": [draws[125], draws[19874]],
            "wins_ties_losses": [sum(d > 1e-9 for d in diffs), sum(abs(d) <= 1e-9 for d in diffs), sum(d < -1e-9 for d in diffs)]}


def main():
    project = Path(sys.argv[1])
    outputs = Path("outputs")
    with ZipFile(next(outputs.glob("HellaSwag_3000_*.zip"))) as bundle:
        original = json.loads(bundle.read("experiment_manifest.json"))
    with ZipFile(outputs / "RouterBench_MMLU_3000跨任务复核结果.zip") as bundle:
        previous = json.loads(bundle.read("frozen_protocol.json"))
    with ZipFile(outputs / "RouterBench_MMLU_3000候选题及七模型评分.zip") as bundle:
        records_bytes = bundle.read("questions_scored.jsonl")
    assert digest(records_bytes) == previous["candidate_data_sha256"]
    records = load_rows(records_bytes)
    episodes = previous["episodes"]
    assert [i for ep in episodes for i in ep["sample_ids"]] == [r["sample_id"] for r in records]
    assert len(records) == 3000 and previous["budget_per_100_questions"] == 300
    models = set(previous["model_order"])
    scores = index_scores(records)
    assert all(values.keys() == models for values in scores.values())
    replay = Replay(project, original)
    methods, control = checks_and_policies(replay, project, original)
    history = check_historical(replay, project, methods)
    print(f"Matched {history} archived reference scores", flush=True)
    features = replay.predict(records)
    actions = trace(replay, records, episodes, features, methods)
    zeroes = trace(replay, records, episodes, features, control)
    pure_actions = {(row["method"], row["sample_id"]): row["model_id"] for row in actions if row["method"].endswith("_rule")}
    assert len(pure_actions) == len(zeroes) == 12000
    assert all(row["model_id"] == pure_actions[row["method"].removesuffix("_zero")+"_rule", row["sample_id"]] for row in zeroes)
    measured = episode_scores(actions, scores)
    assert len(measured) == 480
    grouped = defaultdict(lambda: defaultdict(list))
    output_rows = []
    for (method, seed, episode), value in measured.items():
        grouped[method][episode].append(value)
        output_rows.append({"method": method,"seed": seed,"episode_id": episode,"accuracy": value})
    accuracies = {name: {episode: mean(values) for episode, values in data.items()} for name, data in grouped.items()}
    report = {
        "dataset": "RouterBench original MMLU 0-shot", "sample_count": len(records), "episodes": len(episodes), "budget": replay.budget,
        "historical_episode_scores_reproduced": history, "zero_q_weight_matched_pure_rule_actions": len(zeroes),
        "settings": original["policies"], "accuracy_percent": {name: 100 * mean(data.values()) for name, data in accuracies.items()},
        "same_family_comparisons": [contrast(accuracies, f"{v}_{f}_hybrid", f"{v}_{f}_rule") for v in VERSIONS for f in FAMILIES],
        "updated_hybrids_against_both_updated_rules": [contrast(accuracies, f"updated_{f}_hybrid", f"updated_{r}_rule") for f in FAMILIES for r in FAMILIES],
        "updated_hybrids_against_classroom_rules": [contrast(accuracies, f"updated_{f}_hybrid", f"classroom_{r}_rule") for f in FAMILIES for r in FAMILIES],
        "uncertainty": "Paired 100-item episodes, three-seed mean for the hybrid, 20000 percentile-bootstrap replicates. For the four updated-vs-updated comparisons, the 98.75% intervals are a Bonferroni sensitivity check. Supplementary replay on a question list already used to compare pure DQN. Fixed HellaSwag parameters throughout.",
        "hybrid_q_input": "Both text hybrids and the classroom length hybrid receive text-derived features. The updated length hybrid receives length-derived features, matching its archived post-report inference entry point.",
        "candidate_data_sha256": digest(records_bytes),
    }
    path = outputs / "RouterBench_MMLU_混合规则复核结果.zip"
    items = {"results.json": (json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode(), "episode_scores.jsonl": json_lines(output_rows),
             "mmlu_frozen_protocol.json": (json.dumps(previous, ensure_ascii=False, indent=2)+"\n").encode()}
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=7) as bundle:
        for name, data in items.items(): bundle.writestr(name, data)
    with ZipFile(path) as bundle:
        assert bundle.testzip() is None and all(bundle.read(name)==data for name,data in items.items())
    view = {key: value for key,value in report.items() if key not in ("settings", "uncertainty")}
    print(json.dumps(view,ensure_ascii=False,indent=2), flush=True)


if __name__ == "__main__":
    main()
