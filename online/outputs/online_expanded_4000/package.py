"""Build a scored 2,400/600/1,000 release for each original routing experiment."""

from collections import Counter
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from zipfile import ZIP_DEFLATED, ZipFile
import pyarrow.parquet as pq

from acquire import DB, RESULT, read_plan
from plan import (ALIAS, COUNTS, GROUPS, HERE, INPUT, ORIGINAL, ROOT, SOURCE, fingerprint,
                  group_data, hash_object, jsonl, old_ids, shared, write_json, write_jsonl)

SECRET_PATTERN = re.compile(rb"(?i)\b(?:sk-[a-z0-9_-]{20,}|Bearer\s+[a-z0-9._~-]{16,})\b")


def recorded_attempts(rows, cache, policies):
    expected_rows = {row["id"]: row for row in rows}
    models = {m for group in policies.values() for m in group["models"]}
    expected_pairs = {(qid, model) for qid in expected_rows for model in models if model not in cache.get(qid, {})}
    with sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True) as c:
        c.row_factory = sqlite3.Row
        journal = [dict(r) for r in c.execute("SELECT * FROM attempts ORDER BY rowid")]
    selected = {}
    request_policy = json.loads((shared.HANDOFF / "frozen_policy/protocol.json").read_bytes())
    payload, _, _, _, _, _, limit, repair = shared.source_functions(request_policy)
    traces = set()
    for attempt in journal:
        pair = attempt["qid"], attempt["model"]
        if pair not in expected_pairs or attempt["trace"] in traces or attempt["status"] == "pending":
            raise ValueError("Unexpected, duplicated, or pending API attempt")
        traces.add(attempt["trace"])
        row = expected_rows[pair[0]]
        variant = attempt["variant"]
        expected = repair(row, pair[1], limit, variant) if variant else payload(row, pair[1])
        if json.loads(attempt.pop("request_json")) != expected or attempt["request_sha256"] != hash_object(expected):
            raise ValueError(f"Request differs from original prompt for {pair}")
        attempt["request_body"] = expected
        attempt["usage"] = json.loads(attempt.pop("usage_json") or "null")
        attempt["split"] = row["split"]
        used = attempt["status"] in ("ok", "refused") and pair not in selected
        attempt["used_for_scoring"] = used
        if used:
            selected[pair] = attempt
    if set(selected) != expected_pairs:
        raise ValueError(f"{len(expected_pairs-selected.keys())} planned pairs remain unresolved")
    return journal, selected


def new_response(attempt, question, model, group):
    usage, answer = attempt["usage"], attempt["answer"]
    status = attempt["status"]
    if status == "ok":
        if (answer not in "ABCDEFGHIJ"[:question["options"]] or len(answer) != 1
                or attempt["http_status"] != 200 or attempt["model_returned"] not in {model, ALIAS.get(model)}
                or not usage or usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]):
            raise ValueError("Malformed selected API completion")
    elif attempt["http_status"] != 451 or answer is not None or usage is not None:
        raise ValueError("Unexpected provider refusal")
    if usage:
        a, b = map(Decimal, group["rates"][model])
        estimated = int((a*usage["prompt_tokens"] + b*usage["completion_tokens"]).to_integral_value(
            rounding=ROUND_CEILING))
        if estimated != attempt["booked_micro"]:
            raise ValueError("Recorded charge differs from the frozen reference rate")
    else:
        estimated = None
    response = {
        "status": status, "answer": answer, "parsed": answer is not None,
        "correct": int(answer == question["gold_answer"]), "usage": usage, "estimated_micro_cny": estimated,
        "trace_id": attempt["trace"], "request_sha256": attempt["request_sha256"],
        "response_model": attempt["model_returned"], "output_text": attempt["output_text"],
        "http_status": attempt["http_status"], "elapsed_seconds": attempt["elapsed_seconds"],
        "finish_reason": attempt["finish_reason"], "empty_content": not bool(attempt["output_text"]),
    }
    if attempt["variant"]:
        response["retry_protocol"] = attempt["variant"]
        response["retry_max_tokens"] = attempt["request_body"]["max_tokens"]
    return response


def verify_budget_input(project, group, config, all_rows):
    sys.path.insert(0, str(ROOT / project))
    try:
        replay = importlib.import_module("budget_replay")
        load = replay.make_token_rows if group == "six_token" else replay.make_rows
        for split, raw in all_rows.items():
            rows = list(load(raw, config["output_caps"], config["models"]))
            if len(rows) != COUNTS[split]:
                raise ValueError("Expanded split does not fit its original accounting environment")
    finally:
        sys.path.pop(0)
        for module in ("protocol", "budget_replay", "archived_request", "repair_protocol"):
            sys.modules.pop(module, None)


def verify_holdout(plan, additions, original_rows):
    if shared.digest(SOURCE) != plan["source_sha256"]:
        raise ValueError("Dataset source changed after collection was frozen")
    old_data = {r["id"] for rows in original_rows.values() for r in rows}
    independent_data = set()
    for name, expected in plan["excluded_independent_hashes"].items():
        path = HERE.parent / name / "input/new_questions.jsonl"
        if shared.digest(path) != expected:
            raise ValueError(f"Independent exclusion file changed: {name}")
        independent_data.update(r["id"] for r in jsonl(path))
    src = {r["question_id"]: r["question"] for r in
           pq.read_table(SOURCE, columns=["question_id", "question"]).to_pylist()}
    _, earlier, _ = old_ids(src)
    restricted = earlier | old_data | independent_data
    added = {r["id"] for r in additions}
    new_test = {r["id"] for r in additions if r["split"] == "test"}
    if (len(restricted) != plan["known_prior_question_ids"] or added & (old_data | independent_data)
            or new_test & restricted or len(new_test) != 500):
        raise ValueError("Unexpected expanded test overlap")
    original_stems = {fingerprint(src[i]) for i in old_data | independent_data}
    added_stems = {fingerprint(src[i]) for i in added}
    prior_stems = {fingerprint(src[i]) for i in restricted}
    if (len(added_stems) != len(added) or original_stems & added_stems or
            prior_stems & {fingerprint(src[i]) for i in new_test}):
        raise ValueError("An expanded split repeats a normalized question")
    write_json(RESULT / "split_audit.json", {
        "original_and_reserved_questions": len(old_data | independent_data),
        "prior_ids_checked_against_additional_test": len(restricted),
        "additional_test_ids": len(new_test),
        "additional_test_prior_id_overlap": 0,
        "additional_test_prior_normalized_stem_overlap": 0,
        "additional_questions_prior_independent_overlap": 0,
    })


def build():
    plan, additions, cache = read_plan()
    policies, old = group_data()
    if policies != plan["groups"]:
        raise ValueError("The source budgets, models or historical files changed")
    journal, chosen = recorded_attempts(additions, cache, policies)
    verify_holdout(plan, additions, old["six_token"])
    manifest = dict(plan, api_attempts=len(journal), additional_api_attempts=len(journal) - len(chosen),
                    provider_attempt_statuses=dict(Counter(r["status"] for r in journal)),
                    purchased_tokens=sum((r["usage"] or {}).get("total_tokens", 0) for r in journal),
                    known_estimated_cny=sum(r["booked_micro"] for r in journal if r["usage"]) / 1e6,
                    conservatively_booked_cny=sum(r["booked_micro"] for r in journal) / 1e6,
                    output_groups={})
    for group, config in policies.items():
        directory = RESULT / group
        directory.mkdir(exist_ok=True)
        rows_by_split = {split: list(old[group][split]) for split in COUNTS}
        reuse_sources = []
        for question in additions:
            qid, split = question["id"], question["split"]
            answers = {}
            for model in config["models"]:
                match = cache.get(qid, {}).get(model)
                if match is not None:
                    answers[model] = match["response"]
                    reuse_sources.append({"id": qid, "model": model, "source": match["source"],
                                          "request_sha256": match["response"]["request_sha256"],
                                          "trace_id": match["response"]["trace_id"]})
                else:
                    answers[model] = new_response(chosen[qid, model], question, model, config)
            rows_by_split[split].append(dict({k: v for k, v in question.items() if k != "split"}, responses=answers))
        combined = [row for rows in rows_by_split.values() for row in rows]
        if len({r["id"] for r in combined}) != sum(COUNTS.values()):
            raise ValueError("Expanded data contains a duplicate question ID")
        verify_budget_input(GROUPS[group][0], group, config, rows_by_split)
        write_jsonl(directory / "reused_response_sources.jsonl", reuse_sources)
        relevant_log = [item for item in journal if item["model"] in config["models"]]
        write_jsonl(directory / "additional_api_attempts.jsonl", relevant_log)
        metrics = dict(config, splits={})
        for split, rows in rows_by_split.items():
            data = directory / f"{split}.jsonl"
            write_jsonl(data, rows)
            ids = [row["id"] for row in rows]
            episodes = [{"episode": i // 50, "question_ids": ids[i:i+50]}
                        for i in range(0, len(rows), 50)]
            path = directory / f"{split}_episodes.json"
            write_json(path, {"episode_length": 50, "episodes": episodes})
            metrics["splits"][split] = {
                "rows": len(rows), "original_prefix": ORIGINAL[split],
                "additional_rows": len(rows) - ORIGINAL[split], "sha256": shared.digest(data),
                "episode_manifest_sha256": shared.digest(path),
                "status_counts": dict(Counter(result["status"] for row in rows for result in row["responses"].values())),
            }
        metrics.update({"historical_test_prefix": 500, "new_test_suffix": 500,
                        "additional_attempt_sha256": shared.digest(directory / "additional_api_attempts.jsonl"),
                        "additional_reuse_sources_sha256": shared.digest(directory / "reused_response_sources.jsonl")})
        write_json(directory / "manifest.json", metrics)
        manifest["output_groups"][group] = metrics

    write_json(RESULT / "collection_manifest.json", manifest)
    note = f"""# 两套在线实验的 4,000 题数据

| 实验 | 训练 | 验证 | 测试 | 每 50 题预算 |
| --- | ---: | ---: | ---: | ---: |
| six_token | 2,400 | 600 | 1,000 | 7,500 Total Token |
| three_cny | 2,400 | 600 | 1,000 | ¥0.005853（原参考费率） |

两套数据使用同一份题单。每个分区保留原题序和原作答，新增题追加在末尾。测试集的前 500 题是历史测试题，后 500 题是本次新采集题。新增测试题避开了本地旧项目和前两次独立确认题；新增训练允许复用可核对的旧作答，其来源有单独清单。

新增部分复用 {plan['reused_attempts']:,} 条训练作答。计划新采 {plan['planned_api_calls']:,} 个题目模型对，实际尝试 {len(journal):,} 次。API 返回可核实用量合计 {manifest['purchased_tokens']:,} Token，按原费率估算 ¥{manifest['known_estimated_cny']:.6f}。

两个目录分别包含 train、val、test 的逐题评分与回合清单、模型和预算、复用来源及新增 API 日志。原始 2,000 题的 API 日志可在既有 B 给 A 在线数据交接包中按 trace 和请求哈希定位。

本次交付是扩充后的数据。原策略排名来自原题单。以后报告新测试结果时，可分别报告历史前缀和新增后缀。
"""
    (RESULT / "README.md").write_text(note, encoding="utf-8")
    files = {path.relative_to(RESULT).as_posix(): path for path in RESULT.rglob("*")
             if path.is_file() and path.suffix in {".json", ".jsonl", ".md"}}
    files["input/additional_questions.jsonl"] = INPUT / "additional_questions.jsonl"
    files["input/freeze.json"] = INPUT / "freeze.json"
    key = os.getenv("SILICONFLOW_API_KEY") or shared.KEY_FILE.read_text(encoding="utf-8-sig").strip()
    checksums = {}
    for name, path in files.items():
        data = path.read_bytes()
        if not key or key.encode() in data or SECRET_PATTERN.search(data):
            raise ValueError(f"Credential scan rejected {name}")
        checksums[name] = sha256(data).hexdigest()
    destination = HERE.parent / "在线实验_双套4000题扩充数据.zip"
    with ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
        z.writestr("SHA256SUMS.txt", "".join(f"{value}  {name}\n" for name, value in sorted(checksums.items())))
    with ZipFile(destination) as z:
        assert z.testzip() is None and all(sha256(z.read(n)).hexdigest() == c for n, c in checksums.items())
    print(note, destination, shared.digest(destination))


if __name__ == "__main__":
    build()
