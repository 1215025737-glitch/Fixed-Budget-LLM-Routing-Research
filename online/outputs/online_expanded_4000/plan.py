"""Keep both original split prefixes and freeze shared additional MMLU-Pro items."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROUTING = ROOT / "outputs/mmlupro_5000_confirmation"
INPUT = HERE / "input"
GROUPS = {
    "six_token": ("qwen-six-2000-token-final", "data/scored", {"budget": 7500, "unit": "total_tokens"}),
    "three_cny": ("ladder-qwen25-pro-cny-final", "data", {"budget": 5853, "unit": "micro_CNY"}),
}
COUNTS = {"train": 2400, "val": 600, "test": 1000}
ORIGINAL = {"train": 1200, "val": 300, "test": 500}
SEED = 20261208
PUBLIC = ("id", "question", "options", "category", "gold_answer")
ALIAS = {"Pro/Qwen/Qwen2.5-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct"}
sys.path.insert(0, str(ROUTING))
import collect_new as shared
from prepare import SOURCE, fingerprint, old_ids


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def hash_object(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def group_data():
    policies, data = {}, {}
    for group, (project, name, budget) in GROUPS.items():
        base = ROOT / project
        protocol = read_json(base / "protocol.json")
        manifest = read_json(base / "data/manifest.json")
        policies[group] = dict(budget, models=protocol["models"], episode_length=50,
                               output_caps=protocol["output_token_reservations"], source_files={})
        if group == "three_cny":
            policies[group]["rates"] = manifest["rates_cny_per_million"]
        else:
            policies[group]["rates"] = read_json(shared.HANDOFF / "frozen_policy/protocol.json")[
                "nominal_rates_in_model_order"]
        data[group] = {}
        for split in COUNTS:
            path = base / name / f"{split}.jsonl"
            expected = (read_json(path.with_name(f"{split}_manifest.json"))["sha256"]
                        if group == "six_token" else manifest["splits"][split]["sha256"])
            if shared.digest(path) != expected:
                raise ValueError(f"Original archive hash mismatch: {path}")
            rows = jsonl(path)
            if len(rows) != ORIGINAL[split]:
                raise ValueError("Original split size changed")
            policies[group]["source_files"][split] = dict(path=path.relative_to(ROOT).as_posix(), sha256=expected)
            data[group][split] = rows
    for split in COUNTS:
        for a, b in zip(data["six_token"][split], data["three_cny"][split], strict=True):
            if any(a[key] != b[key] for key in PUBLIC):
                raise ValueError(f"Original two cohorts are not paired in {split}")
    return policies, data


def usable_cache(excluded, source, models, render, payload):
    found = defaultdict(dict)
    for project in sorted(ROOT.iterdir()):
        if not project.is_dir() or not project.name.startswith(("qwen-", "ladder-", "siliconflow-")):
            continue
        for path in sorted(project.rglob("*.jsonl")):
            if path.stem not in {"train", "val", "test", "reuse", "pilot", "response_scores", "scores"}:
                continue
            for row in jsonl(path):
                qid = row.get("id")
                if qid in excluded or qid not in source or not isinstance(row.get("responses"), dict):
                    continue
                candidates = set(row["responses"]) & models - found[qid].keys()
                if not candidates:
                    continue
                rendered = render(source[qid])
                if rendered is None:
                    continue
                question, gold = rendered
                if (row.get("gold_answer") != gold or any(row.get(k) != v for k, v in question.items())):
                    continue
                for model in candidates:
                    result = row["responses"][model]
                    usage = result.get("usage")
                    answer = result.get("answer")
                    match = hash_object(payload(question, model))
                    if (result.get("status") == "ok" and result.get("parsed") is True and isinstance(usage, dict)
                            and answer in list("ABCDEFGHIJ"[:question["options"]])
                            and result.get("correct") == int(answer == gold)
                            and result.get("response_model") in {model, ALIAS.get(model)}
                            and result.get("request_sha256") == match
                            and usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
                            and usage["completion_tokens"] <= 48):
                        found[qid][model] = {
                            "response": result, "source": path.relative_to(ROOT).as_posix(),
                        }
    return {qid: results for qid, results in found.items() if results}


def stratified(buckets, count, generator):
    """Round robin over categories, reallocating slots when a category runs out."""
    result = []
    while len(result) < count:
        eligible = [bucket for _, bucket in sorted(buckets.items()) if bucket]
        generator.shuffle(eligible)
        if not eligible:
            raise ValueError("Insufficient questions after applying exclusions")
        for bucket in eligible:
            result.append(bucket.pop())
            if len(result) == count:
                break
    return result


def main():
    if INPUT.exists():
        raise FileExistsError("The expansion plan is already frozen")
    policies, data = group_data()
    models = set(m for group in policies.values() for m in group["models"])
    request_policy = read_json(shared.HANDOFF / "frozen_policy/protocol.json")
    payload = shared.source_functions(request_policy)[0]
    sys.path.insert(0, str(ROOT / "qwen-six-2000"))
    from prepare_data import render

    source_sha = shared.digest(SOURCE)
    if source_sha != read_json(ROOT / "siliconflow-live/data/manifest.json")["source_sha256"]:
        raise ValueError("Local corpus differs from the original source")
    columns = ["question_id", "question", "options", "answer_index", "category"]
    source = {r["question_id"]: r for r in pq.read_table(SOURCE, columns=columns).to_pylist()}
    old = {r["id"] for rows in data["six_token"].values() for r in rows}
    held_out = set()
    held_out_files = {}
    for d in ("mmlupro_5000_confirmation", "mmlupro_soft_budget_independent"):
        path = HERE.parent / d / "input/new_questions.jsonl"
        expected = read_json(path.with_name("question_freeze.json"))["question_file_sha256"]
        if shared.digest(path) != expected:
            raise ValueError("Independent confirmation input hash mismatch")
        held_out.update(r["id"] for r in jsonl(path))
        held_out_files[d] = expected
    if len(held_out) != 1500 or old & held_out:
        raise ValueError("Unexpected independent dataset overlap")
    exact_stems = {fingerprint(source[qid]["question"]) for qid in old | held_out}
    cache = usable_cache(old | held_out, source, models, render, payload)
    cached_rows = defaultdict(list)
    selected_cache = {}
    for qid in sorted(cache, key=lambda qid: (-len(cache[qid]), qid)):
        stem = fingerprint(source[qid]["question"])
        if stem in exact_stems:
            continue
        question, gold = render(source[qid])
        cached_rows[question["category"]].append(dict(question, gold_answer=gold, split="train"))
        selected_cache[qid] = cache[qid]
        exact_stems.add(stem)
        if len(selected_cache) >= COUNTS["train"] - ORIGINAL["train"]:
            break
    _, seen_in_archives, _ = old_ids(source)
    previously_seen = seen_in_archives | old | held_out
    exact_stems.update(fingerprint(source[qid]["question"]) for qid in previously_seen)
    buckets = defaultdict(list)
    for qid, raw in sorted(source.items()):
        stem = fingerprint(raw["question"])
        if qid in previously_seen or stem in exact_stems:
            continue
        rendered = render(raw)
        if rendered is None:
            continue
        question, gold = rendered
        buckets[question["category"]].append(dict(question, gold_answer=gold))
        exact_stems.add(stem)
    generator = random.Random(SEED)
    for bucket in (*buckets.values(), *cached_rows.values()):
        generator.shuffle(bucket)
    splits = {}
    for split in ("test", "val", "train"):
        want = COUNTS[split] - ORIGINAL[split]
        reused = stratified(cached_rows, len(selected_cache), generator) if split == "train" and selected_cache else []
        fresh = [dict(row, split=split) for row in stratified(buckets, want - len(reused), generator)]
        splits[split] = reused + fresh
        generator.shuffle(splits[split])
    selected = [row for split in COUNTS for row in splits[split]]
    if (len({row["id"] for row in selected}) != 2000 or set(row["id"] for row in selected) & (old | held_out)
            or {row["id"] for row in splits["test"]} & previously_seen):
        raise ValueError("Frozen additional data overlap a restricted pool")
    all_expected = {(r["id"], m) for r in selected for m in models if m not in selected_cache.get(r["id"], {})}
    estimate = {}
    for group, config in policies.items():
        estimate[group] = 0.0
        for model in config["models"]:
            counts = sum((r["id"], model) in all_expected for r in selected)
            observed = [r["responses"][model]["estimated_micro_cny"] for r in data[group]["test"]
                        if r["responses"][model]["estimated_micro_cny"] is not None]
            estimate[group] += counts * sum(observed) / len(observed) / 1e6
    INPUT.mkdir()
    write_jsonl(INPUT / "additional_questions.jsonl", selected)
    write_jsonl(INPUT / "reused_train_responses.jsonl",
                ({"id": qid, "responses": responses} for qid, responses in sorted(selected_cache.items())))
    write_json(INPUT / "freeze.json", {
        "source": "TIGER-Lab/MMLU-Pro test", "source_sha256": source_sha, "seed": SEED,
        "frozen_utc": datetime.now(timezone.utc).isoformat(), "groups": policies,
        "final_split_sizes": COUNTS, "original_split_sizes": ORIGINAL, "episode_length": 50,
        "additional_questions_sha256": shared.digest(INPUT / "additional_questions.jsonl"),
        "reused_train_responses_sha256": shared.digest(INPUT / "reused_train_responses.jsonl"),
        "excluded_independent_questions": len(held_out), "excluded_independent_hashes": held_out_files,
        "known_prior_question_ids": len(previously_seen), "train_questions_with_reuse": len(selected_cache),
        "reused_attempts": sum(map(len, selected_cache.values())), "planned_api_calls": len(all_expected),
        "nominal_estimated_cny": round(sum(estimate.values()), 6),
        "additional_category_counts": {s: dict(Counter(r["category"] for r in questions)) for s, questions in splits.items()},
    })
    print(json.dumps({k: v for k, v in read_json(INPUT / "freeze.json").items()
                      if k in ("final_split_sizes", "reused_attempts", "planned_api_calls", "nominal_estimated_cny")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
