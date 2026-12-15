"""Collect and export the six frozen Qwen responses on the archived new question list."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Event, Lock, local
from time import monotonic, sleep
from uuid import uuid4

import requests


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HANDOFF = (ROOT.parent / "MMLUPro-5000-Handoff"
           / "A给B_MMLU-Pro5000新题独立复核交接包_20261207")
INPUT = HERE / "input"
RESULT = HERE / "results"
LEDGER = RESULT / "attempts.sqlite"
ENDPOINT = "https://api.siliconflow.cn/v1/chat/completions"
KEY_FILE = ROOT / "siliconflow-live/api_key.txt"
TRANSIENT = {"transport", "service_error", "limited"}
TERMINAL = {"ok", "refused"}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_inputs():
    plan = json.loads((INPUT / "question_freeze.json").read_bytes())
    policy_file = HANDOFF / "frozen_policy/protocol.json"
    for path, field in (
        (INPUT / "new_questions.jsonl", "question_file_sha256"),
        (INPUT / "episode_manifest.json", "episode_manifest_sha256"),
        (policy_file, "frozen_policy_sha256"),
    ):
        if digest(path) != plan[field]:
            raise ValueError(f"Frozen checksum mismatch for {path.name}")
    policy = json.loads(policy_file.read_bytes())
    selected = [json.loads(line) for line in (INPUT / "new_questions.jsonl").read_bytes().splitlines()]
    episode_manifest = json.loads((INPUT / "episode_manifest.json").read_bytes())
    episodes = episode_manifest["episodes"]
    episode_length = episode_manifest["episode_length"]
    expected_count = plan["questions"]
    order = [(episode["episode"], qid) for episode in episodes for qid in episode["question_ids"]]
    if (episode_length != 50 or not episodes or len(episodes) * episode_length != expected_count
            or any(ep["episode"] != i or len(ep["question_ids"]) != episode_length
                   for i, ep in enumerate(episodes))
            or order != [(row["episode"], row["id"]) for row in selected]
            or len({qid for _, qid in order}) != expected_count):
        raise ValueError("Frozen episode order or shape differs")
    models = policy["models_in_action_order"]
    if len(models) != 6 or len(set(models)) != 6 or len(selected) != expected_count:
        raise ValueError("Incorrect frozen question count or model pool")
    return plan, policy, selected


def source_functions(policy):
    archive = HANDOFF / "request_protocol"
    for name, expected in (("archived_request.py", policy["original_prompt_sha256"]),
                           ("repair_protocol.py", policy["repair_protocol_sha256"])):
        if digest(archive / name) != expected:
            raise ValueError(f"Frozen request source hash mismatch for {name}")
    sys.path[:0] = [str(archive), str(ROOT / "qwen-six-2000-parsed")]
    from archived_request import payload
    from repair_answers import api_result, cost
    from pilot import parse
    from repair_protocol import RETRY_MAX_TOKENS, RETRY_MODEL, RETRY_VARIANTS, retry_payload
    return payload, parse, api_result, cost, RETRY_MODEL, RETRY_VARIANTS, RETRY_MAX_TOKENS, retry_payload


class Collector:
    def __init__(self, policy, key, cap, read_timeout=70, request_functions=None, response_aliases=None):
        self.models = policy["models_in_action_order"]
        (self.payload, self.parse, self.parse_repair, self.cost, self.retry_model,
         self.variants, self.retry_tokens, self.retry_payload) = (
             request_functions if request_functions is not None else source_functions(policy))
        self.key = key
        self.cap = cap
        self.read_timeout = read_timeout
        self.response_aliases = response_aliases or {}
        self.lock = Lock()
        self.stop = Event()
        self.local = local()
        self.rejected = set()
        self.db = sqlite3.connect(LEDGER, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS attempts(
            trace TEXT PRIMARY KEY, qid INTEGER NOT NULL, model TEXT NOT NULL, variant TEXT,
            request_sha256 TEXT NOT NULL, request_json TEXT NOT NULL, started_utc TEXT NOT NULL,
            status TEXT NOT NULL, hold_micro INTEGER NOT NULL, booked_micro INTEGER NOT NULL,
            http_status INTEGER, elapsed_seconds REAL, response_text TEXT, answer TEXT,
            usage_json TEXT, model_returned TEXT, output_text TEXT, finish_reason TEXT)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS attempts_pair ON attempts(qid, model)")
        self.db.execute("CREATE INDEX IF NOT EXISTS attempts_booked ON attempts(booked_micro)")
        pending = self.db.execute("SELECT COUNT(*) FROM attempts WHERE status='pending'").fetchone()[0]
        if pending:
            raise RuntimeError(f"{pending} interrupted in-flight requests need reconciliation in the journal")

    def history(self, row, model):
        with self.lock:
            return self.db.execute("SELECT * FROM attempts WHERE qid=? AND model=? ORDER BY rowid",
                                   (row["id"], model)).fetchall()

    def send(self, row, model, variant, body):
        text = json.dumps(body, sort_keys=True)
        fingerprint = sha256(text.encode()).hexdigest()
        trace = uuid4().hex
        input_bound = len(text.encode("utf-8")) + 256
        output_bound = body["max_tokens"] + body.get("thinking_budget", 0)
        held = self.cost(model, input_bound, output_bound)
        with self.lock, self.db:
            if self.stop.is_set():
                raise RuntimeError("Collection stopped")
            used = self.db.execute("SELECT COALESCE(SUM(booked_micro),0) FROM attempts").fetchone()[0]
            if used + held > self.cap:
                self.stop.set()
                raise RuntimeError("Collection cost cap reached. The paid calls are saved for resuming")
            self.db.execute("""INSERT INTO attempts(trace,qid,model,variant,request_sha256,request_json,
                              started_utc,status,hold_micro,booked_micro) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                            (trace, row["id"], model, variant, fingerprint, text, utcnow(), "pending", held, held))
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers["Authorization"] = "Bearer " + self.key
        status, answer, usage, returned, content, finish, code, raw = "transport", None, None, None, None, None, None, None
        latency_start = monotonic()
        cooldown = 0
        try:
            reply = self.local.session.post(ENDPOINT, json=body, headers={"X-Trace-Id": trace},
                                            timeout=(12, self.read_timeout), allow_redirects=False)
            code, raw = reply.status_code, reply.text.replace(self.key, "[REDACTED]")
            hint = reply.headers.get("Retry-After", "")
            cooldown = min(120, int(hint)) if hint.isdecimal() else 0
            if code == 200:
                try:
                    obj = json.loads(raw)
                    usage = obj["usage"]
                    quantities = [usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")]
                    returned = obj["model"]
                    if (any(type(n) is not int or n < 0 for n in quantities)
                            or not 0 < quantities[2] == sum(quantities[:2])
                            or quantities[0] > input_bound or quantities[1] > output_bound
                            or returned not in (model, self.response_aliases.get(model, model))):
                        raise ValueError("API response model or usage differs")
                    choice = obj["choices"][0]
                    message = choice["message"]
                    content = message.get("content")
                    finish = choice.get("finish_reason")
                    if variant:
                        status, _, answer = self.parse_repair(reply, row, variant, held)
                    else:
                        answer = self.parse(raw, row) or None
                        status = "ok" if answer else "unparsed"
                except (ValueError, KeyError, IndexError, TypeError):
                    status, usage = "review", None
            elif code == 451:
                status = "refused"
            elif code == 429:
                status = "limited"
            elif 500 <= code < 600:
                status = "service_error"
            elif code == 400 and variant in {"json_schema", "prefilled_choice", "tool_choice"}:
                status = "format_rejected"
                with self.lock:
                    self.rejected.add(variant)
            else:
                status = "review"
        except requests.RequestException:
            pass
        elapsed = round(monotonic() - latency_start, 4)
        if usage:
            booked = self.cost(model, usage["prompt_tokens"], usage["completion_tokens"])
        else:
            booked = 0 if code in {400, 401, 402, 403, 404, 429, 451} else held
        with self.lock, self.db:
            self.db.execute("""UPDATE attempts SET status=?,booked_micro=?,http_status=?,elapsed_seconds=?,
                               response_text=?,answer=?,usage_json=?,model_returned=?,output_text=?,
                               finish_reason=? WHERE trace=?""",
                            (status, booked, code, elapsed, raw, answer, json.dumps(usage), returned,
                             content if isinstance(content, str) else None, finish, trace))
            if status == "review":
                self.stop.set()
        if status == "review":
            raise RuntimeError(f"Unexpected HTTP/API protocol for {row['id']}/{model}, HTTP {code}. See journal")
        return status, cooldown

    def collect_pair(self, item):
        row, model = item
        history = self.history(row, model)
        if any(record["status"] in TERMINAL for record in history):
            return
        plan = [(None, self.payload(row, model))]
        if model == self.retry_model:
            for variant in self.variants:
                try:
                    plan.append((variant, self.retry_payload(row, model, self.retry_tokens, variant)))
                except ValueError:
                    continue
        for variant, body in plan:
            if variant in self.rejected:
                continue
            completed = [r for r in history if r["variant"] == variant and r["status"] not in TRANSIENT]
            if completed and (variant is not None or model == self.retry_model):
                continue
            for retry in range(4):
                status, cooldown = self.send(row, model, variant, body)
                if status in TERMINAL:
                    return
                if status not in TRANSIENT and (status != "unparsed" or model == self.retry_model):
                    break
                if retry < 3:
                    sleep(max(cooldown, 20 if status == "limited" else 2 ** retry))
            if status in TRANSIENT:
                return  # Retain failure for a separately resumable recovery pass.

    def export(self, rows, plan, policy):
        scored_rows, audit_rows = [], []
        for row in rows:
            responses = {}
            for model in self.models:
                records = self.history(row, model)
                winner = next((r for r in records if r["status"] in TERMINAL), None)
                final = winner if winner is not None else (records[-1] if records else None)
                for record in records:
                    event = dict(record)
                    event["request_body"] = json.loads(event.pop("request_json"))
                    event["usage"] = json.loads(event.pop("usage_json") or "null")
                    event["used_for_scoring"] = winner is not None and winner["trace"] == record["trace"]
                    audit_rows.append(event)
                if final is None:
                    raise RuntimeError(f"No attempt exists for {row['id']}/{model}")
                letter = final["answer"] if winner is not None else None
                usage = json.loads(final["usage_json"] or "null")
                responses[model] = {
                    "status": final["status"] if winner is not None else "error",
                    "answer": letter, "parsed": letter is not None, "correct": int(letter == row["gold_answer"]),
                    "usage": usage, "trace_id": final["trace"], "request_sha256": final["request_sha256"],
                    "response_model": final["model_returned"], "output_text": final["output_text"],
                    "http_status": final["http_status"], "elapsed_seconds": final["elapsed_seconds"],
                    "finish_reason": final["finish_reason"], "request_variant": final["variant"],
                    "estimated_micro_cny": final["booked_micro"] if usage else None,
                }
            scored_rows.append(dict(row, responses=responses))
        scored = RESULT / "new_questions_scored.jsonl"
        log = RESULT / "api_attempts.jsonl"
        manifest = RESULT / "collection_manifest.json"
        episode_file = RESULT / "episode_manifest.json"
        episode_file.write_bytes((INPUT / "episode_manifest.json").read_bytes())
        for path, entries in ((scored, scored_rows), (log, audit_rows)):
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in entries),
                            encoding="utf-8", newline="\n")
        summary = Counter(result["status"] for row in scored_rows for result in row["responses"].values())
        requests_by_status = Counter(r["status"] for r in audit_rows)
        token_usage = {name: sum((r["usage"] or {}).get(name, 0) for r in audit_rows)
                       for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
        effective_start = min(r["started_utc"] for r in audit_rows)
        result = dict(plan, endpoint=ENDPOINT, models=self.models, request_protocol="A's archived_request.py",
                      prompt_and_example_parameters=self.payload(rows[0], self.models[0]),
                      allowed_repair_variants=self.variants,
                      nominal_rates_cny_per_million=policy["nominal_rates_in_model_order"],
                      started_utc=effective_start, finished_utc=utcnow(), scored_counts=dict(summary),
                      status_counts_attempts=dict(requests_by_status), retry_count=len(audit_rows) - len(rows) * len(self.models),
                      score_sha256=digest(scored), api_attempts_file=log.name, api_attempts_sha256=digest(log),
                      api_tokens_including_retries=token_usage,
                      known_usage_estimated_cny=sum(r["booked_micro"] for r in audit_rows if r["usage"]) / 1e6,
                      conservatively_booked_cny=sum(r["booked_micro"] for r in audit_rows) / 1e6)
        manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if len(rows) == 500:
            subprocess.run([sys.executable, "-B", str(HANDOFF / "check_new_questions.py"), str(scored), str(episode_file)],
                           check=True)
        print(json.dumps(dict(scored_counts=dict(summary), requests=len(audit_rows), usage=token_usage)))


def main():
    global INPUT, RESULT, LEDGER, HANDOFF
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("verify", "collect", "export"), required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cap-cny", type=float, default=2)
    parser.add_argument("--read-timeout", type=int, default=70)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--handoff", type=Path, default=HANDOFF)
    args = parser.parse_args()
    if not 1 <= args.workers <= 24 or not 0 < args.cap_cny <= 12 or not 10 <= args.read_timeout <= 240:
        parser.error("Invalid worker count, monetary spend cap, or read timeout")
    INPUT = args.output_dir.resolve() / "input"
    RESULT = args.output_dir.resolve() / "results"
    LEDGER = RESULT / "attempts.sqlite"
    HANDOFF = args.handoff.resolve()
    plan, policy, rows = load_inputs()
    if args.mode == "verify":
        funcs = source_functions(policy)
        assert all(funcs[0](row, model)["max_tokens"] == 48
                   for row in rows for model in policy["models_in_action_order"])
        print(f"Verified {len(rows)} frozen questions and {len(rows) * len(policy['models_in_action_order'])} request bodies")
        return
    RESULT.mkdir(exist_ok=True)
    key = ""
    if args.mode == "collect":
        key = os.getenv("SILICONFLOW_API_KEY") or KEY_FILE.read_text(encoding="utf-8-sig").strip()
        if not key:
            raise ValueError("SiliconFlow API key is empty")
    collector = Collector(policy, key, int(args.cap_cny * 1_000_000), args.read_timeout)
    try:
        if args.mode == "collect":
            jobs = [(row, model) for row in rows for model in collector.models]
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for index, _ in enumerate(pool.map(collector.collect_pair, jobs), 1):
                    if index % 100 == 0:
                        print(f"Reviewed {index}/{len(jobs)} model-question pairs", flush=True)
        collector.export(rows, plan, policy)
    finally:
        collector.db.close()


if __name__ == "__main__":
    main()
