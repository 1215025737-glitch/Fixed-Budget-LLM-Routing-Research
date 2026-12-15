"""Resume only the missing attempts from the frozen nine-model request plan."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_CEILING
import os
from queue import Empty, Queue
import sqlite3
from threading import Lock

from plan import ALIAS, COUNTS, HERE, INPUT, ORIGINAL, jsonl, read_json, shared

RESULT = HERE / "results"
DB = RESULT / "attempts.sqlite"


def read_plan():
    manifest = read_json(INPUT / "freeze.json")
    for file, name in (("additional_questions.jsonl", "additional_questions_sha256"),
                       ("reused_train_responses.jsonl", "reused_train_responses_sha256")):
        if shared.digest(INPUT / file) != manifest[name]:
            raise ValueError(f"Frozen input hash mismatch: {file}")
    rows = jsonl(INPUT / "additional_questions.jsonl")
    cache = {row["id"]: row["responses"] for row in jsonl(INPUT / "reused_train_responses.jsonl")}
    if (len({r["id"] for r in rows}) != len(rows) or len(rows) != 2000 or
            any(sum(r["split"] == name for r in rows) != n - ORIGINAL[name] for name, n in COUNTS.items()) or
            not cache.keys() <= {r["id"] for r in rows if r["split"] == "train"}):
        raise ValueError("Frozen inputs do not match the paired expansion")
    return manifest, rows, cache


def run(workers, cap_cny, read_timeout):
    plan, rows, cache = read_plan()
    rates = {model: tuple(map(Decimal, amounts)) for group in plan["groups"].values()
             for model, amounts in group["rates"].items()}
    queues = {model: Queue() for model in rates}
    complete = set()
    if DB.exists():
        with sqlite3.connect(DB) as connection:
            complete = set(connection.execute(
                "SELECT DISTINCT qid,model FROM attempts WHERE status IN ('ok','refused')"))
    for row in rows:
        for model, queue in queues.items():
            pair = row["id"], model
            if pair not in complete and model not in cache.get(row["id"], {}):
                queue.put((row, model))
    missing = sum(q.qsize() for q in queues.values())
    if missing + len(complete) != plan["planned_api_calls"]:
        raise ValueError("Saved ledger does not match this frozen collection plan")
    if not missing:
        print("All planned model/question records are already complete")
        return
    RESULT.mkdir(exist_ok=True)
    shared.LEDGER = DB
    key = os.getenv("SILICONFLOW_API_KEY") or shared.KEY_FILE.read_text(encoding="utf-8-sig").strip()
    if not key:
        raise ValueError("SiliconFlow API key is empty")
    policy = read_json(shared.HANDOFF / "frozen_policy/protocol.json")
    payload, parse, parse_repair, _, model, variants, limit, repair = shared.source_functions(policy)

    def cost(model_id, tokens_in, tokens_out):
        a, b = rates[model_id]
        return int((a*tokens_in + b*tokens_out).to_integral_value(rounding=ROUND_CEILING))

    compat = payload, parse, parse_repair, cost, model, variants, limit, repair
    collector = shared.Collector({"models_in_action_order": tuple(queues)}, key, int(cap_cny * 1_000_000),
                                 read_timeout, request_functions=compat, response_aliases=ALIAS)
    lock = Lock()
    done = 0

    def lane(queue):
        nonlocal done
        while not collector.stop.is_set():
            try:
                item = queue.get_nowait()
            except Empty:
                return
            try:
                collector.collect_pair(item)
            except BaseException:
                collector.stop.set()
                raise
            with lock:
                done += 1
                if done % 250 == 0:
                    print(f"Reviewed {done}/{missing} missing pairs", flush=True)

    print(f"Dispatching {missing} missing pairs across {len(queues)} models", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=workers*len(queues)) as pool:
            tasks = [pool.submit(lane, queue) for queue in queues.values()
                     for _ in range(min(workers, queue.qsize()))]
            for task in as_completed(tasks):
                task.result()
        successful = collector.db.execute(
            "SELECT count(*) FROM (SELECT DISTINCT qid,model FROM attempts WHERE status IN ('ok','refused'))"
        ).fetchone()[0]
        print(f"Accepted {successful}/{plan['planned_api_calls']} new model/question pairs", flush=True)
        if successful != plan["planned_api_calls"]:
            raise SystemExit(2)
    finally:
        collector.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers-per-model", type=int, default=8)
    parser.add_argument("--cap-cny", type=float, default=3.2)
    parser.add_argument("--read-timeout", type=int, default=70)
    args = parser.parse_args()
    if not 1 <= args.workers_per_model <= 12 or not 0 < args.cap_cny <= 12 or not 10 <= args.read_timeout <= 240:
        parser.error("Invalid worker count, fee cap, or read timeout")
    run(args.workers_per_model, args.cap_cny, args.read_timeout)


if __name__ == "__main__":
    main()
