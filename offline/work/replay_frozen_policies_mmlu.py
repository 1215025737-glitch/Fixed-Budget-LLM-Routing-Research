import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from plan_hellaswag_experiment_one import Replay, digest, json_lines
from score_hellaswag_replay import compare, episode_scores, index_scores, load_rows, missing_pairs


def package(output, protocol, report, episode_rows):
    contents = {
        "frozen_protocol.json": protocol,
        "results.json": (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode(),
        "episode_scores.jsonl": json_lines(episode_rows),
    }
    target = output / "RouterBench_MMLU_3000跨任务复核结果.zip"
    staged = Path("work/routerbench_mmlu_replay_staged.zip")
    with ZipFile(staged, "w", ZIP_DEFLATED, compresslevel=7) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    with ZipFile(staged) as archive:
        assert archive.testzip() is None
        assert all(archive.read(name) == value for name, value in contents.items())
    staged.replace(target)


def main():
    project = Path(sys.argv[1])
    output = Path.cwd() / "outputs"
    questions_path = output / "RouterBench_MMLU_3000候选题及七模型评分.zip"
    with ZipFile(questions_path) as source:
        audit_bytes = source.read("selection_audit.json")
        audit = json.loads(audit_bytes)
        data = source.read("questions_scored.jsonl")
    assert digest(data) == audit["files_sha256"]["questions_scored.jsonl"]
    records = load_rows(data)
    ids = [row["sample_id"] for row in records]
    assert len(ids) == len(set(ids)) == audit["selected_questions"] == 3000
    assert all(sid.startswith("mmlu-") for sid in ids)
    subject_counts = dict(sorted(Counter(row["subject"] for row in records).items()))
    assert len(subject_counts) == audit["selected_subjects"] == 57

    with ZipFile(next(output.glob("HellaSwag_3000_*.zip"))) as source:
        original_protocol = source.read("experiment_manifest.json")
    original = json.loads(original_protocol)
    assert audit["model_order"] == original["replay"]["models_in_action_order"]
    scores = index_scores(records)
    assert all(set(scores[sid]) == set(audit["model_order"]) for sid in ids)
    assert original["replay"]["budget"] == 300
    episodes = [{"episode_id": f"mmlu_{index // 100 + 1:02d}", "sample_ids": ids[index:index + 100]}
                for index in range(0, len(ids), 100)]
    assert len(episodes) == 30 and all(len(item["sample_ids"]) == 100 for item in episodes)
    protocol = {
        "dataset": "RouterBench 0-shot original MMLU", "source": audit["source"],
        "source_snapshot_sha256": audit["source_snapshot_sha256"], "candidate_data_sha256": digest(data),
        "candidate_screening_sha256": digest(audit_bytes), "original_frozen_policy_manifest_sha256": digest(original_protocol),
        "selection": audit["selection"], "questions": len(ids), "episodes": episodes, "subject_counts": subject_counts,
        "budget_per_100_questions": 300, "model_order": audit["model_order"], "simulated_costs": original["replay"]["simulated_costs_in_action_order"],
        "frozen_policies": {name: original["policies"][name] for name in ("classroom_report", "after_report")},
        "checked_source_records": audit["accessible_mmlu_pro_question_records_checked"],
        "scope": "Cross-task analysis. Candidate screening removed exact and near matches within the accessible group MMLU-Pro records.",
        "primary": "Change in pure DQN minus its corresponding length rule gap, updated minus classroom",
        "secondary": "Change in pure DQN accuracy, updated minus classroom",
        "evaluation": "Archive model correctness. Three frozen seeds per DQN, per-episode seed means, 20,000 paired percentile-bootstrap resamples. Neither predictor nor policies were fit to the MMLU data.",
    }
    frozen = (json.dumps(protocol, ensure_ascii=False, indent=2) + "\n").encode()
    Path("work/routerbench_mmlu_frozen_protocol.json").write_bytes(frozen)
    print(f"Frozen {len(ids)} scored prompts in {len(episodes)} paired episodes", flush=True)

    replay = Replay(project, original)
    history = replay.verify_history(project)
    print(f"Verified {history['archived_episode_scores_exactly_matched']} historical episode scores", flush=True)
    actions = replay.actions(records, episodes, replay.predict(records), 0)
    assert len(actions) == len(records) * 8 and not missing_pairs(actions, scores)
    measured = episode_scores(actions, scores)
    assert len(measured) == len(episodes) * 8
    summary = compare(actions, scores)
    episodes_by_run = defaultdict(list)
    spending = defaultdict(float)
    skips = defaultdict(int)
    for row in actions:
        key = row["method"], row["seed"], row["episode_id"]
        spending[key] += row["cost"]
        skips[key] += row["model_id"] is None
    episode_rows = []
    for (method, seed, episode_id), accuracy in measured.items():
        key = method, seed, episode_id
        assert spending[key] <= replay.budget
        episodes_by_run[(method, seed)].append(accuracy)
        episode_rows.append({"method": method, "seed": seed, "episode_id": episode_id, "accuracy": accuracy,
                             "cost": spending[key], "skips": skips[key]})
    report = {"protocol_sha256": digest(frozen), "questions": len(records), "subjects": len(subject_counts),
              "historical_verification": history, "replay_summary": summary,
              "per_run_accuracy_percent": [{"method": method, "seed": seed, "accuracy_percent": 100 * mean(values)}
                                            for (method, seed), values in episodes_by_run.items()],
              "pytorch_version": replay.torch_version}
    package(output, frozen, report, episode_rows)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
