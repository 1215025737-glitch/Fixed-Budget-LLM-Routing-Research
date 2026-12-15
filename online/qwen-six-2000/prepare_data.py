"""Build the expanded six-model question lists and a request-level reuse cache."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "siliconflow-live"
EXPANDED = ROOT.parent / "qwen-five-2000"
sys.path.insert(0, str(ORIGINAL))

from collect import QWEN_EXPERIMENT_RATES
from full_data_report import TERMINAL
from pilot import payload
from seven_replay import MAX_QUESTION_BYTES, input_token_bound


MODELS = tuple(QWEN_EXPERIMENT_RATES)
COUNTS = {"train": 1200, "val": 300, "test": 500}
OLD_SPLITS = ("smoke", "pilot", "train", "val", "test")
DEV = ("train", "val")
RESTORED = "Qwen/Qwen3.5-35B-A3B"
FIVE_MODELS = tuple(model for model in MODELS if model != RESTORED)
SEED = 20261126


def digest(raw):
    return sha256(raw).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def checked_jsonl(path, expected_sha, expected_count):
    raw = path.read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError(f"Source checksum differs: {path}.")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != expected_count or len({row["id"] for row in rows}) != expected_count:
        raise ValueError(f"Source count or distinct IDs differ: {path}.")
    return raw, rows


def normalized_stem(question):
    return " ".join(question.casefold().split())


def render(source):
    options = [(i, text.strip()) for i, text in enumerate(source["options"])
               if text and text.strip() != "N/A"]
    positions = [i for i, _ in options]
    if source["answer_index"] not in positions or not 2 <= len(positions) <= 10:
        return None
    question = source["question"].strip() + "\n" + "\n".join(
        f"{chr(65 + i)}. {text}" for i, (_, text) in enumerate(options)
    )
    if len(question.encode("utf-8")) > MAX_QUESTION_BYTES:
        return None
    row = dict(id=source["question_id"], question=question, options=len(positions),
               category=source["category"])
    return row, chr(65 + positions.index(source["answer_index"]))


def score_map(questions, scored, source_by_id, models):
    result = {}
    for question, row in zip(questions, scored, strict=True):
        qid = question["id"]
        source_question, gold = render(source_by_id[qid])
        responses = row["responses"]
        if (question != source_question or row["gold_answer"] != gold
                or any(row.get(key) != value for key, value in question.items())
                or set(responses) != set(models)):
            raise ValueError(f"Source question or model set changed: {qid}.")
        for model, response in responses.items():
            fingerprint = digest(json.dumps(payload(question, model), sort_keys=True).encode())
            if (response["request_sha256"] != fingerprint or response["status"] not in TERMINAL
                    or response["correct"] != int(response["answer"] == gold)):
                raise ValueError(f"Scored response differs from its request: {qid}/{model}.")
            usage = response["usage"]
            if usage is not None:
                prompt, completion, total = (usage[key] for key in
                                              ("prompt_tokens", "completion_tokens", "total_tokens"))
                reserve = input_token_bound(question, model) + 48
                if (any(type(value) is not int or value < 0 for value in (prompt, completion, total))
                        or not 0 < total == prompt + completion <= reserve or completion > 48):
                    raise ValueError(f"Scored token ledger is invalid: {qid}/{model}.")
        result[qid] = row
    return result


def old_scores(old_questions, source_by_id):
    dev = ORIGINAL / "artifacts/qwen_development"
    test = ORIGINAL / "artifacts/qwen_final_test"
    dev_index = read_json(dev / "summary.json")
    test_index = read_json(test / "collection_summary.json")
    if (not dev_index["complete"] or dev_index["model_order"] != list(MODELS)
            or test_index["completed_attempts"] != test_index["expected_attempts"]
            or list(test_index["by_model"]) != list(MODELS)):
        raise ValueError("Original six-model archives are incomplete.")
    indexes = {**dev_index["splits"], "test": test_index}
    roots = {**dict.fromkeys(DEV, dev), "test": test}
    scores, source_files = {}, {}
    for split in COUNTS:
        path = roots[split] / f"{split}.jsonl"
        checksum = indexes[split]["export_sha256"]
        _, rows = checked_jsonl(path, checksum, len(old_questions[split]))
        scores.update(score_map(old_questions[split], rows, source_by_id, MODELS))
        source_files[path.relative_to(ROOT.parent).as_posix()] = checksum
    return scores, source_files


def fresh_test(source_rows, excluded, excluded_stems):
    rng = random.Random(SEED)
    shuffled = list(source_rows)
    rng.shuffle(shuffled)
    seen = set(excluded_stems)
    buckets = defaultdict(list)
    for source in shuffled:
        stem = normalized_stem(source["question"])
        if source["question_id"] in excluded or stem in seen:
            continue
        rendered = render(source)
        if rendered:
            question, answer = rendered
            buckets[question["category"]].append((question, answer))
            seen.add(stem)
    categories = sorted(buckets)
    rng.shuffle(categories)
    quota = Counter(categories[i % len(categories)] for i in range(COUNTS["test"]))
    test = []
    for category, count in quota.items():
        test.extend(buckets[category][-count:])
    rng.shuffle(test)
    return test


def write_new_or_identical(files):
    for path, raw in files.items():
        if path.exists() and path.read_bytes() != raw:
            raise FileExistsError(f"Existing experiment input differs: {path}.")
    for path, raw in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(raw)
            temporary.replace(path)


def prepare():
    old = read_json(ORIGINAL / "data/manifest.json")
    expanded = read_json(EXPANDED / "data/manifest.json")
    source = ORIGINAL / "private/test-source.parquet"
    source_sha = digest(source.read_bytes())
    if (source_sha != old["source_sha256"] or source_sha != expanded["source_sha256"]
            or expanded["model_order"] != list(FIVE_MODELS)):
        raise ValueError("Local benchmark archives disagree with the expected source and model pool.")
    source_rows = pq.read_table(source, columns=["question_id", "question", "options",
                                                 "answer_index", "category"]).to_pylist()
    source_by_id = {row["question_id"]: row for row in source_rows}
    if len(source_by_id) != len(source_rows):
        raise ValueError("MMLU-Pro source has duplicate question IDs.")

    old_questions = {
        split: checked_jsonl(ORIGINAL / f"data/{split}.jsonl", old["splits"][split]["sha256"],
                             old["splits"][split]["rows"])[1]
        for split in OLD_SPLITS
    }
    expanded_public = {
        split: checked_jsonl(EXPANDED / f"data/{split}.jsonl", expanded["splits"][split]["sha256"],
                             count)
        for split, count in COUNTS.items()
    }
    excluded = {row["id"] for rows in old_questions.values() for row in rows}
    excluded.update(row["id"] for _, rows in expanded_public.values() for row in rows)
    excluded_stems = {normalized_stem(source_by_id[qid]["question"]) for qid in excluded}
    legacy, source_files = old_scores(old_questions, source_by_id)

    files, splits, answers, reuse = {}, {}, {}, []
    for split in DEV:
        public_raw, questions = expanded_public[split]
        path = EXPANDED / f"artifacts/dataset/{split}.jsonl"
        index = read_json(path.with_name(f"{split}_manifest.json"))
        if index["public_sha256"] != digest(public_raw) or index["rows"] != COUNTS[split]:
            raise ValueError(f"Expanded public list does not match scored manifest: {split}.")
        _, rows = checked_jsonl(path, index["sha256"], COUNTS[split])
        scores = score_map(questions, rows, source_by_id, FIVE_MODELS)
        source_files[path.relative_to(ROOT.parent).as_posix()] = index["sha256"]
        cached_attempts = 0
        for question in questions:
            qid = question["id"]
            if qid in answers:
                raise ValueError(f"Expanded train and validation overlap: {qid}.")
            answers[qid] = scores[qid]["gold_answer"]
            responses = dict(scores[qid]["responses"])
            if qid in legacy:
                original = legacy[qid]["responses"]
                if any(responses[model] != original[model] for model in FIVE_MODELS):
                    raise ValueError(f"Expanded cache disagrees with an original first attempt: {qid}.")
                responses[RESTORED] = original[RESTORED]
            retained = {model: responses[model] for model in MODELS if model in responses}
            cached_attempts += len(retained)
            reuse.append(dict(**question, gold_answer=answers[qid], responses=retained))
        files[ROOT / f"data/{split}.jsonl"] = public_raw
        splits[split] = dict(rows=len(questions), sha256=digest(public_raw),
                             cached_attempts=cached_attempts,
                             new_attempts=len(questions) * len(MODELS) - cached_attempts)

    legacy_used = {record["id"] for record in reuse if RESTORED in record["responses"]}
    if legacy_used != set(legacy) or len(legacy_used) != 1000:
        raise ValueError("Expected exactly 1,000 original attempts for Qwen3.5-35B-A3B.")

    fresh = fresh_test(source_rows, excluded, excluded_stems)
    test_ids = {question["id"] for question, _ in fresh}
    test_stems = {normalized_stem(source_by_id[qid]["question"]) for qid in test_ids}
    if (len(fresh) != COUNTS["test"] or len(test_ids) != len(fresh) or len(test_stems) != len(fresh)
            or test_ids & excluded or test_stems & excluded_stems):
        raise ValueError("New test split overlaps past question IDs or normalized stems.")
    answers.update({question["id"]: answer for question, answer in fresh})
    test_raw = b"".join(encode(question) + b"\n" for question, _ in fresh)
    files[ROOT / "data/test.jsonl"] = test_raw
    splits["test"] = dict(rows=len(fresh), sha256=digest(test_raw), cached_attempts=0,
                          new_attempts=len(fresh) * len(MODELS),
                          category_counts=dict(Counter(question["category"] for question, _ in fresh)))
    answer_raw = encode(answers) + b"\n"
    reuse_raw = b"".join(encode(record) + b"\n" for record in reuse)
    files[ROOT / "private/answers.json"] = answer_raw
    files[ROOT / "private/reuse.jsonl"] = reuse_raw
    reused_count = sum(split["cached_attempts"] for split in splits.values())
    if (len(answers), len(reuse), reused_count) != (2000, 1500, 8500):
        raise ValueError("Expanded scores do not match the 2,000-question collection plan.")
    manifest = dict(benchmark=expanded["benchmark"], source_partition=expanded["source_partition"],
                    source_sha256=source_sha, model_order=list(MODELS), seed=SEED, splits=splits,
                    answers_sha256=digest(answer_raw),
                    reuse=dict(rows=len(reuse), attempts=reused_count, sha256=digest(reuse_raw),
                               source_exports=source_files),
                    test_freshness=dict(prior_projects=[ORIGINAL.name, EXPANDED.name],
                                        excluded_ids=len(excluded), excluded_stems=len(excluded_stems),
                                        overlap_ids=0, overlap_stems=0))
    files[ROOT / "data/manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_new_or_identical(files)
    for split, info in splits.items():
        print(f"{split}: {info['rows']} questions, {info['cached_attempts']} cached, {info['new_attempts']} new")


if __name__ == "__main__":
    prepare()
