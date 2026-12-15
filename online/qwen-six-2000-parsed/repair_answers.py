"""Supplement unparseable Qwen3.5-27B records from the six-model benchmark."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from uuid import uuid4

import requests


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.with_name("qwen-six-2000-repaired")
SCORED = ROOT / "artifacts/dataset"
FREEZE = ROOT / "artifacts/experiment/frozen.json"
LEDGER = ROOT / "private/parse_retries.sqlite"
sys.path.insert(0, str(ROOT / "engine"))

from collect import BASE, QWEN_EXPERIMENT_RATES, cost
from pilot import payload
from repair_protocol import (
    RETRY_MAX_TOKENS, RETRY_MODEL, RETRY_VARIANTS, output_allowance, restore_option, retry_payload, rotated_question,
)


COUNTS = {"train": 112, "val": 29, "test": 87}
SPEND_CAP = 1_500_000
TRANSIENT = {"limited", "service_error", "transport", "interrupted"}


def digest(raw):
    return sha256(raw).hexdigest()


def request_digest(body):
    return digest(json.dumps(body, sort_keys=True).encode())


def load_split(split):
    source = SOURCE / "artifacts/dataset"
    index = json.loads((source / f"{split}_manifest.json").read_bytes())
    raw = (source / f"{split}.jsonl").read_bytes()
    public = (SOURCE / f"data/{split}.jsonl").read_bytes()
    if digest(raw) != index["sha256"] or digest(public) != index["public_sha256"]:
        raise ValueError(f"Source data hash changed: {split}.")
    rows, targets = [], []
    models = set(QWEN_EXPERIMENT_RATES)
    for line, question_line in zip(raw.splitlines(), public.splitlines(), strict=True):
        row, question = json.loads(line), json.loads(question_line)
        if any(row[k] != v for k, v in question.items()) or set(row["responses"]) != models:
            raise ValueError(f"Question or model set differs: {split}/{row['id']}.")
        rows.append(row)
        for model, record in row["responses"].items():
            if record["request_sha256"] != request_digest(payload(question, model)):
                raise ValueError(f"Archived hash mismatch: {split}/{row['id']}/{model}.")
            if record["status"] == "refused":
                if record["http_status"] != 451 or record["answer"] is not None:
                    raise ValueError(f"Unexpected refusal: {split}/{row['id']}/{model}.")
                continue
            if record["status"] != "ok" or record["correct"] != int(record["answer"] == row["gold_answer"]):
                raise ValueError(f"Unexpected status or score: {split}/{row['id']}/{model}.")
            if record["parsed"]:
                continue
            if (model != RETRY_MODEL or record["finish_reason"] != "length" or record["answer"] is not None
                    or (record["usage"] or {}).get("completion_tokens") != 48):
                raise ValueError(f"Unexpected unparsed response: {split}/{row['id']}/{model}.")
            targets.append(row)
    if len(rows) != index["rows"] or len({row["id"] for row in rows}) != len(rows) or len(targets) != COUNTS[split]:
        raise ValueError(f"Original split or audited repair counts differ: {split}.")
    return index, rows, targets


def open_ledger():
    LEDGER.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(LEDGER, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        """CREATE TABLE IF NOT EXISTS attempts (
            split TEXT NOT NULL, qid INTEGER NOT NULL, number INTEGER NOT NULL,
            variant TEXT NOT NULL, digest TEXT NOT NULL, trace TEXT NOT NULL,
            status TEXT NOT NULL, micro INTEGER NOT NULL, started REAL NOT NULL,
            elapsed REAL, http INTEGER, answer TEXT, raw TEXT,
            PRIMARY KEY(split,qid,number)
        )"""
    )
    db.execute("DROP INDEX IF EXISTS one_pending")
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_pending_per_question ON attempts(split,qid) WHERE status='pending'")
    db.commit()
    return db


def api_result(response, row, variant, held):
    if response.status_code == 429:
        return "limited", 0, None
    if response.status_code == 451:
        return "refused", 0, None
    if response.status_code == 400 and variant == "json_schema":
        return "schema_rejected", held, None
    if response.status_code == 400 and variant in {"prefilled_choice", "tool_choice"}:
        return "format_rejected", held, None
    if 500 <= response.status_code < 600:
        return "service_error", held, None
    if response.status_code != 200:
        return "review", held, None
    try:
        body = response.json()
        usage = body["usage"]
        inp, out, total = (usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        if (any(type(n) is not int or n < 0 for n in (inp, out, total))
                or total != inp + out or total == 0 or out > output_allowance(variant)
                or body.get("model") != RETRY_MODEL):
            return "review", held, None
        amount = cost(RETRY_MODEL, inp, out)
        if amount > held:
            return "review", held, None
        message = body["choices"][0]["message"]
        content = message.get("content")
    except (ValueError, KeyError, TypeError, IndexError):
        return "review", held, None
    answer = None
    if variant == "tool_choice":
        try:
            calls = message["tool_calls"]
            if len(calls) == 1 and calls[0]["function"]["name"] == "record_answer":
                result = json.loads(calls[0]["function"]["arguments"])
                if isinstance(result, dict) and set(result) == {"answer"}:
                    answer = result["answer"]
        except (ValueError, KeyError, IndexError, TypeError):
            pass
    elif isinstance(content, str):
        if variant == "json_schema":
            try:
                result = json.loads(content)
                if isinstance(result, dict) and set(result) == {"answer"}:
                    answer = result["answer"]
            except ValueError:
                pass
        elif variant == "plain_letter":
            answer = content.strip()
        else:
            matched = re.fullmatch(r"(?:final answer\s*:\s*)?([A-J])\.?", content.strip(), flags=re.IGNORECASE)
            if matched:
                answer = matched.group(1).upper()
    if isinstance(answer, str) and len(answer) == 1 and answer in "ABCDEFGHIJ"[:row["options"]]:
        return "ok", amount, restore_option(row, variant, answer)
    return "unparsed", amount, None


def attempt(db, session, split, row, variant):
    body = retry_payload(row, RETRY_MODEL, RETRY_MAX_TOKENS, variant)
    trace = uuid4().hex
    held = cost(RETRY_MODEL, len(json.dumps(body, ensure_ascii=False).encode("utf-8")) + 256, output_allowance(variant))
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT coalesce(sum(micro),0) FROM attempts").fetchone()[0] + held > SPEND_CAP:
            raise RuntimeError("The reference spending cap of 1.50 CNY has been reached.")
        number = db.execute("SELECT coalesce(max(number),0)+1 FROM attempts WHERE split=? AND qid=?",
                            (split, row["id"])).fetchone()[0]
        db.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,NULL)",
                   (split, row["id"], number, variant, request_digest(body), trace, "pending", held, time.time()))
    tick = time.monotonic()
    seconds = 0
    try:
        reply = session.post(BASE + "/chat/completions", json=body, headers={"X-Trace-Id": trace},
                             timeout=(12, 70), allow_redirects=False)
        status, amount, answer = api_result(reply, row, variant, held)
        code, raw = reply.status_code, reply.text
        value = reply.headers.get("Retry-After", "")
        seconds = int(value) if value.isdecimal() else 0
    except requests.RequestException as exc:
        status, amount, answer = "transport", held, None
        code, raw = None, json.dumps({"transport_error": type(exc).__name__})
    with db:
        db.execute("UPDATE attempts SET status=?,micro=?,elapsed=?,http=?,answer=?,raw=? WHERE trace=?",
                   (status, amount, time.monotonic() - tick, code, answer, raw, trace))
    return status, code, seconds


def lookup(db, split, qid):
    return list(db.execute("SELECT * FROM attempts WHERE split=? AND qid=? ORDER BY number", (split, qid)))


def collect(db, matrices, session):
    prefer_letter = db.execute("SELECT 1 FROM attempts WHERE status='schema_rejected' LIMIT 1").fetchone() is not None
    rejected_formats = {row[0] for row in db.execute("SELECT DISTINCT variant FROM attempts WHERE status='format_rejected'")}
    unresolved = []
    for split, subset in matrices.items():
        for index, row in enumerate(subset, 1):
            prior = lookup(db, split, row["id"])
            if any(record["status"] == "ok" for record in prior):
                continue
            if any(record["status"] in {"pending", "refused", "review"} for record in prior):
                raise RuntimeError(f"Existing request needs review at {split}/{row['id']}.")
            done = False
            variants = RETRY_VARIANTS[1:] if prefer_letter else RETRY_VARIANTS
            for variant in variants:
                if variant in rejected_formats:
                    continue
                if variant == "rotated_choice":
                    try:
                        rotated_question(row)
                    except ValueError:
                        continue
                if any(record["variant"] == variant
                       and record["status"] in {"unparsed", "schema_rejected", "format_rejected"} for record in prior):
                    continue
                for retry in range(4):
                    status, code, seconds = attempt(db, session, split, row, variant)
                    if status in TRANSIENT:
                        print(f"{split}/{row['id']}: {status}, HTTP {code}", flush=True)
                        if retry == 3:
                            raise RuntimeError(f"Unresolved transient failure in {split}/{row['id']}.")
                        time.sleep(max(seconds, 62 if status == "limited" else (2 ** (retry + 1))))
                        continue
                    if status == "ok":
                        done = True
                    elif status == "schema_rejected":
                        prefer_letter = True
                        print("Schema request rejected. Trying the single-letter format.", flush=True)
                    elif status == "format_rejected":
                        rejected_formats.add(variant)
                    elif status not in {"unparsed", "format_rejected"}:
                        raise RuntimeError(f"Unresolved {status} at {split}/{row['id']}, HTTP {code}.")
                    break
                if done:
                    break
            if not done:
                unresolved.append((split, row["id"]))
            if done and (index <= 3 or index % 10 == 0 or index == len(subset)):
                print(f"{split}: {index}/{len(subset)} processed, latest valid format {variant}", flush=True)
            time.sleep(0.2)
    return unresolved


def run_lane(key, matrices):
    with sqlite3.connect(LEDGER, timeout=30) as db, requests.Session() as session:
        db.row_factory = sqlite3.Row
        session.headers["Authorization"] = "Bearer " + key
        return collect(db, matrices, session)


def save(path, value, *, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    if lines:
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in value)
    else:
        content = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    temp.write_bytes(content.encode("utf-8"))
    temp.replace(path)
    return digest(content.encode("utf-8"))


def export(db, split, source):
    index, rows, targets = source
    lineage = []
    for row in targets:
        old = row["responses"][RETRY_MODEL]
        entry = next((r for r in lookup(db, split, row["id"]) if r["status"] == "ok"), None)
        if entry is None:
            raise RuntimeError(f"Still missing a valid answer at {split}/{row['id']}.")
        answer = entry["answer"]
        variant = entry["variant"]
        if (len(answer) != 1 or answer not in "ABCDEFGHIJ"[:row["options"]]
                or entry["digest"] != request_digest(retry_payload(row, RETRY_MODEL, RETRY_MAX_TOKENS, variant))):
            raise ValueError(f"Invalid recorded repair at {split}/{row['id']}.")
        reply = json.loads(entry["raw"])
        usage = reply["usage"]
        recovered = dict(
            status="ok", answer=answer, parsed=True, correct=int(answer == row["gold_answer"]),
            empty_content=not bool((reply["choices"][0]["message"].get("content") or "").strip()),
            usage=usage, estimated_micro_cny=entry["micro"], reserved_micro_cny=0,
            finish_reason=reply["choices"][0]["finish_reason"], response_model=reply["model"],
            elapsed_seconds=entry["elapsed"], http_status=entry["http"], request_sha256=entry["digest"],
            trace_id=entry["trace"], original_request_sha256=old["request_sha256"],
            original_trace_id=old["trace_id"], retry_max_tokens=RETRY_MAX_TOKENS, retry_protocol=variant,
        )
        if split == "test" and entry["started"] < FREEZE.stat().st_mtime:
            raise ValueError("A test repair was requested before the replacement policy freeze.")
        row["responses"][RETRY_MODEL] = recovered
        lineage.append(dict(id=row["id"], model=RETRY_MODEL, answer=answer, correct=recovered["correct"],
                            total_tokens=usage["total_tokens"], original_trace_id=old["trace_id"],
                            retry_trace_id=entry["trace"], variant=variant))
    if any(not response["parsed"] and response["status"] != "refused"
           for row in rows for response in row["responses"].values()):
        raise ValueError(f"Unresolved response persists in {split}.")
    new_hash = save(SCORED / f"{split}.jsonl", rows, lines=True)
    result = dict(rows=len(rows), sha256=new_hash, public_sha256=index["public_sha256"],
                  original_scored_sha256=index["sha256"], replaced_attempts=len(lineage),
                  retry_correct=sum(row["correct"] for row in lineage),
                  variant_counts=dict(Counter(row["variant"] for row in lineage)),
                  retained_refusals=[{"id": row["id"], "model": model} for row in rows
                                     for model, r in row["responses"].items() if r["status"] == "refused"],
                  retry_lineage=lineage)
    if split == "test":
        result["frozen_sha256"] = digest(FREEZE.read_bytes())
    save(SCORED / f"{split}_manifest.json", result)
    print(f"{split}: {len(lineage)} valid replacements, {result['retry_correct']} correct.", flush=True)


def write_attempt_summary(db):
    stats = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
    save(SCORED / "parse_repair_summary.json", {
        "attempt_status_counts": stats,
        "reference_charge_micro": db.execute(
            "SELECT coalesce(sum(micro),0) FROM attempts WHERE status IN ('ok','unparsed')").fetchone()[0],
        "total_charges_and_reserves_micro": db.execute("SELECT coalesce(sum(micro),0) FROM attempts").fetchone()[0],
        "spending_cap_micro": SPEND_CAP,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "test"))
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--resume-interrupted", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.stage == "test" and not FREEZE.is_file():
        parser.error("Freeze the retrained policy before requesting test replacements.")
    if args.stage != "test" and FREEZE.is_file():
        parser.error("Development responses have already been frozen.")
    names = ("train",) if args.stage == "pilot" else ("test",) if args.stage == "test" else ("train", "val")
    matrices = {split: load_split(split) for split in names}
    requests_by_split = {split: info[2] for split, info in matrices.items()}
    if args.stage == "pilot":
        requests_by_split["train"] = requests_by_split["train"][:6]
    key = args.key_file.read_text(encoding="utf-8-sig").strip()
    if not key or any(c.isspace() for c in key):
        raise ValueError("Invalid API credential file.")
    with open_ledger() as db:
        if args.resume_interrupted:
            with db:
                db.execute("UPDATE attempts SET status='interrupted' WHERE status='pending'")
        if db.execute("SELECT 1 FROM attempts WHERE status='pending' LIMIT 1").fetchone():
            raise RuntimeError("An earlier request is pending. Check the prior process before resuming.")
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                lanes = [{split: rows[i::args.workers] for split, rows in requests_by_split.items()}
                         for i in range(args.workers)]
                pending = [pool.submit(run_lane, key, lane) for lane in lanes]
                unresolved = [key for future in pending for key in future.result()]
            if unresolved:
                raise RuntimeError(f"No valid option returned for these targets: {unresolved}.")
            if args.stage != "pilot":
                for name, source in matrices.items():
                    export(db, name, source)
        finally:
            write_attempt_summary(db)


if __name__ == "__main__":
    main()
