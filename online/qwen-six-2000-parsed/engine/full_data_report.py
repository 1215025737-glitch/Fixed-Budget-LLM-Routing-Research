"""Audit and export the frozen seven-model training and validation data."""
import argparse
from collections import Counter
import hashlib
import json
import sqlite3

from collect import DEVELOPMENT_RATES, ROOT, cost
from pilot import parse, payload, questions

RATES_FOR_EXPORT = DEVELOPMENT_RATES
SPLIT_SIZES = {"train": 600, "val": 150}
TERMINAL = {"ok", "limited", "transport", "service_error", "refused"}
ARTIFACTS = ROOT / "artifacts"


def score_attempt(row, question, gold, model):
    """Validate request provenance and score a single recorded attempt."""
    encoded = json.dumps(payload(question, model), sort_keys=True).encode()
    if hashlib.sha256(encoded).hexdigest() != row["digest"]:
        raise ValueError(f"Request digest differs for {row['stage']}/{row['qid']}/{model}")

    status = row["status"]
    answer = None
    usage = None
    estimate = None
    finish_reason = None
    response_model = None
    empty_content = None
    if status == "ok":
        response = json.loads(row["raw"])
        usage = response["usage"]
        choices = response.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") or {}
        content = message.get("content") if isinstance(message, dict) else None
        empty_content = content is None or (isinstance(content, str) and not content.strip())
        finish_reason = choice.get("finish_reason")
        response_model = response.get("model")
        estimate = cost(model, usage["prompt_tokens"], usage["completion_tokens"])
        if estimate != row["micro"]:
            raise ValueError(f"Cost estimate differs for {row['stage']}/{row['qid']}/{model}")
        answer = parse(row["raw"], question) or None
    return {
        "status": status,
        "answer": answer,
        "parsed": bool(answer),
        "correct": int(answer == gold) if status in TERMINAL else None,
        "empty_content": empty_content,
        "usage": usage,
        "estimated_micro_cny": estimate,
        "reserved_micro_cny": 0 if status == "ok" else row["micro"],
        "finish_reason": finish_reason,
        "response_model": response_model,
        "elapsed_seconds": row["elapsed"],
        "http_status": row["http"],
        "request_sha256": row["digest"],
        "trace_id": row["trace"],
    }


def summarize(responses):
    statuses = Counter(record["status"] for record in responses)
    completed = sum(statuses[status] for status in TERMINAL)
    correct = sum(record["correct"] or 0 for record in responses)
    return {
        "completed": completed,
        "statuses": dict(statuses),
        "correct": correct,
        "accuracy": correct / len(responses) if completed == len(responses) else None,
        "parsed": sum(bool(record.get("parsed")) for record in responses),
        "empty_success_responses": sum(bool(record.get("empty_content")) for record in responses),
        "estimated_micro_cny": sum(record.get("estimated_micro_cny") or 0 for record in responses),
        "reserved_micro_cny": sum(record.get("reserved_micro_cny") or 0 for record in responses),
        "reported_reasoning_tokens": sum(
            (((record.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            for record in responses
        ),
    }


def export_split(db, split, labels, rates=RATES_FOR_EXPORT, *, expected_questions=None):
    source = questions(split)
    question_ids = {q["id"] for q in source}
    expected = SPLIT_SIZES[split] if expected_questions is None else expected_questions
    if len(source) != expected or len(question_ids) != expected:
        raise ValueError(f"Unexpected number of distinct questions in {split}")
    rows = db.execute(
        "SELECT stage, qid, model, digest, trace, status, micro, elapsed, http, raw "
        "FROM experiment_v2 WHERE stage = ?",
        (split,),
    )
    observed = {(row["qid"], row["model"]): row for row in rows if row["model"] in rates}
    if any(qid not in question_ids for qid, _ in observed):
        raise ValueError(f"Found a recorded {split} request outside the frozen question list")

    examples = []
    for question in source:
        qid = question["id"]
        gold_answer = labels[str(qid)]
        if gold_answer not in "ABCDEFGHIJ"[:question["options"]] or len(gold_answer) != 1:
            raise ValueError(f"Invalid gold answer for {split}/{qid}")
        responses = {}
        for model in rates:
            attempt = observed.get((qid, model))
            responses[model] = (
                score_attempt(attempt, question, gold_answer, model)
                if attempt is not None
                else {"status": "missing", "correct": None}
            )
        examples.append({**question, "gold_answer": gold_answer, "responses": responses})

    by_model = {
        model: summarize([example["responses"][model] for example in examples])
        for model in rates
    }
    return examples, {
        "questions": len(examples),
        "expected_attempts": len(examples) * len(rates),
        "completed_attempts": sum(stats["completed"] for stats in by_model.values()),
        "by_model": by_model,
    }


def export_development(rates, output, *, allow_partial=False,
                       cost_note="Usage estimates use reference uncached rates, including the higher DeepSeek time band. Reservations are not invoiced amounts."):
    labels = json.loads((ROOT / "private/development_answers.json").read_bytes())
    manifest = json.loads((ROOT / "data/manifest.json").read_bytes())
    db_file = (ROOT / "private/calls.sqlite").as_uri()
    examples = {}
    splits = {}
    with sqlite3.connect(db_file + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        for split in SPLIT_SIZES:
            examples[split], splits[split] = export_split(db, split, labels, rates)
    train_ids = {q["id"] for q in examples["train"]}
    if train_ids.intersection(q["id"] for q in examples["val"]):
        raise ValueError("Training and validation question IDs overlap")

    expected = sum(stats["expected_attempts"] for stats in splits.values())
    completed = sum(stats["completed_attempts"] for stats in splits.values())
    print(f"{len(rates)}-model development data: {completed}/{expected} terminal first attempts.")
    incomplete = completed != expected
    if incomplete:
        for split, stats in splits.items():
            for model, counts in stats["by_model"].items():
                if counts["completed"] < stats["questions"]:
                    print(f"{split} {model}: {counts['completed']}/{stats['questions']}")
        if not allow_partial:
            raise SystemExit("Collection is incomplete. Use --allow-partial to export an interim snapshot.")

    if incomplete:
        output = output.with_name(output.name + "_partial")
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in examples.items():
        filename = split + ".jsonl"
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        (output / filename).write_bytes(raw)
        splits[split].update(
            source_sha256=manifest["splits"][split]["sha256"],
            export_file=filename,
            export_sha256=hashlib.sha256(raw).hexdigest(),
        )
    summary = {
        "complete": not incomplete,
        "expected_attempts": expected,
        "completed_attempts": completed,
        "model_order": list(rates),
        "uncached_cny_per_million_input_output_tokens": rates,
        "source_sha256": manifest["source_sha256"],
        "scope": "train and validation first attempts",
        "scoring": "Terminal failures and answers that fail strict JSON parsing earn zero.",
        "cost": cost_note,
        "splits": splits,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true", help="Write an interim export in a separate directory.")
    args = parser.parse_args()
    export_development(RATES_FOR_EXPORT, ARTIFACTS / "full_development", allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
