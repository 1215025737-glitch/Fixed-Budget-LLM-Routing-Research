import ast
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from plan_hellaswag_experiment_one import Replay, digest, json_lines
from score_hellaswag_replay import compare, episode_scores


TASKS = ("winogrande", "arc-challenge")
ORDER_SEED = "20261212"


def prompt_text(raw):
    messages = ast.literal_eval(raw)
    if not isinstance(messages, list) or len(messages) != 1:
        raise ValueError("Expected one RouterBench zero-shot prompt")
    text = messages[0]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty RouterBench prompt")
    return text


def frozen_order(sample_id):
    return hashlib.sha256(f"{ORDER_SEED}:{sample_id}".encode("ascii")).digest()


def build_protocol(frame, models, history_ids):
    plans = {}
    for task in TASKS:
        rows = frame.loc[frame.sample_id.str.startswith(task + ".")].copy()
        binary = rows[models].isin([0, 1]).all(axis=1)
        eligible = rows[binary].drop_duplicates(subset=["sample_id"]).copy()
        eligible["question"] = eligible["prompt"].map(prompt_text)
        eligible = eligible.drop_duplicates(subset=["question"])
        records = list(eligible[["sample_id", "question"]].to_dict("records"))
        records.sort(key=lambda row: frozen_order(row["sample_id"]))
        used = len(records) // 100 * 100
        assert used and history_ids.isdisjoint(row["sample_id"] for row in records)
        selected = records[:used]
        episodes = [{"episode_id": f"{task}_{i // 100 + 1:02d}", "sample_ids": [row["sample_id"] for row in selected[i:i + 100]]}
                    for i in range(0, used, 100)]
        plans[task] = {"raw_rows": len(rows), "eligible_rows": len(records), "unused_tail_rows": len(records) - used,
                       "used_rows": used, "selected_source_splits": dict(Counter(row["sample_id"].split(".")[1] for row in selected)),
                       "episodes": episodes, "records": selected}
    return plans


def evaluate(frame, replay, plans):
    results, episode_rows = {}, []
    for task, plan in plans.items():
        records, episodes = plan["records"], plan["episodes"]
        sample_ids = [record["sample_id"] for record in records]
        scores = frame.set_index("sample_id").loc[sample_ids, replay.models].to_dict("index")
        features = replay.predict(records)
        actions = replay.actions(records, episodes, features, 0)
        assert len(actions) == len(sample_ids) * 8
        actual = episode_scores(actions, scores)
        assert len(actual) == len(episodes) * 8
        results[task] = compare(actions, scores)
        results[task]["questions"] = len(sample_ids)
        for (method, seed, episode), accuracy in sorted(actual.items()):
            episode_rows.append({"dataset": task, "method": method, "seed": seed, "episode_id": episode, "accuracy": accuracy})
        print(json.dumps({"dataset": task, **results[task]}, indent=2), flush=True)
    return results, episode_rows


def main():
    from profile_routerbench import load_frame

    project = Path(sys.argv[1])
    with ZipFile(next(Path("outputs").glob("HellaSwag_3000_*.zip"))) as original:
        plan = json.loads(original.read("experiment_manifest.json"))
    raw_path = Path(sys.argv[2])
    raw_hash = digest(raw_path.read_bytes())
    assert raw_hash == "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"
    frame = load_frame(raw_path)
    assert not frame.sample_id.duplicated().any()
    historical_ids = set(frame.loc[frame.sample_id.str.startswith("hellaswag.val."), "sample_id"])
    models = plan["replay"]["models_in_action_order"]
    plans = build_protocol(frame, models, historical_ids)
    protocol = {"data_source": "https://huggingface.co/datasets/withmartian/routerbench", "source_file_sha256": raw_hash,
                "seed_and_order": f"Sort all unique eligible IDs by SHA-256({ORDER_SEED}:sample_id). Use leading complete 100-question episodes per task.",
                "budget_per_100_questions": 300, "original_model_order": models, "policies": plan["policies"],
                "primary": "(updated pure DQN − updated length rule) − (classroom pure DQN − classroom length rule)",
                "secondary": "updated pure DQN − classroom pure DQN", "unit": "Paired episode after averaging the three frozen DQN seeds",
                "confidence_intervals": "Descriptive two-sided 95% percentile bootstrap, 20,000 replicates, tasks reported separately, no retuning",
                "tasks": {name: {key: value for key, value in task.items() if key != "records"} for name, task in plans.items()}}
    frozen_bytes = (json.dumps(protocol, ensure_ascii=False, indent=2) + "\n").encode()
    Path("work/cross_task_frozen_protocol.json").write_bytes(frozen_bytes)
    replay = Replay(project, plan)
    historical = replay.verify_history(project)
    print(f"Verified {historical['archived_episode_scores_exactly_matched']} historical episode scores", flush=True)
    results, scores = evaluate(frame, replay, plans)
    report = {"protocol_sha256": digest(frozen_bytes), "history_regression_check": historical, "cross_task_results": results}
    result_bytes = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode()
    Path("work/cross_task_results.json").write_bytes(result_bytes)
    files = {"frozen_protocol.json": frozen_bytes, "results.json": result_bytes, "episode_scores.jsonl": json_lines(scores)}
    bundle = Path("outputs/RouterBench_跨任务复核结果.zip")
    with ZipFile(bundle, "w", ZIP_DEFLATED, compresslevel=7) as output:
        for name, data in files.items():
            output.writestr(name, data)
    with ZipFile(bundle) as output:
        assert output.testzip() is None and all(output.read(name) == data for name, data in files.items())


if __name__ == "__main__":
    main()
