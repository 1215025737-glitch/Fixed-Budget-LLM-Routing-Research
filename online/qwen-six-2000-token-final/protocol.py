"""Verify the packaged six-model records and fixed token protocol."""

from decimal import Decimal, ROUND_CEILING
import hashlib
import json
from pathlib import Path

from archived_request import payload
from repair_protocol import RETRY_MAX_TOKENS, RETRY_MODEL, RETRY_VARIANTS, output_allowance, retry_payload

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SCORED = DATA / "scored"
COUNTS = {"train": 1200, "val": 300, "test": 500}
SEEDS = (0, 1, 2)
EPISODE_LENGTH = 50
PUBLIC_FIELDS = ("id", "question", "options", "category")

QWEN_EXPERIMENT_RATES = {
    'Qwen/Qwen3.5-9B': ('0.5', '4'),
    'Qwen/Qwen3.5-27B': ('0.6', '4.8'),
    'Qwen/Qwen3.5-35B-A3B': ('0.4', '3.2'),
    'Qwen/Qwen3-14B': ('0.5', '2'),
    'Qwen/Qwen3-32B': ('1', '4'),
    'Qwen/Qwen3-30B-A3B-Instruct-2507': ('0.7', '2.8'),
}
ALL_RATES = QWEN_EXPERIMENT_RATES
MODELS = tuple(QWEN_EXPERIMENT_RATES)

def cost(model, inp, out):
    a,b = map(Decimal,ALL_RATES[model])
    return int((inp*a + out*b).to_integral_value(rounding=ROUND_CEILING))

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def digest(path):
    return sha(path.read_bytes())

def read_json(path):
    return json.loads(path.read_bytes())

def checked_rows(path, expected_sha, count):
    raw = path.read_bytes()
    if sha(raw) != expected_sha:
        raise ValueError(f"Manifest checksum differs: {path.name}")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != count or len({row["id"] for row in rows}) != count:
        raise ValueError(f"Unexpected row count or duplicate ID: {path.name}")
    return rows

def load_plan():
    plan = read_json(DATA / "manifest.json")
    models = plan["model_order"]
    if models != list(QWEN_EXPERIMENT_RATES) or len(models) != 6:
        raise ValueError("The question plan must preserve the original six Qwen models and order.")
    if {split: plan["splits"][split]["rows"] for split in COUNTS} != COUNTS:
        raise ValueError("The question plan must contain the 1200/300/500 split.")
    ids = set()
    for split, count in COUNTS.items():
        questions = checked_rows(DATA / f"{split}.jsonl", plan["splits"][split]["sha256"], count)
        if ids.intersection(row["id"] for row in questions):
            raise ValueError("The train, validation and test question IDs must be disjoint.")
        ids.update(row["id"] for row in questions)
    return plan

def request_fingerprint(body):
    return sha(json.dumps(body, sort_keys=True).encode())

def validate_response(question, gold, model, response, split):
    location = f"{split}/{question['id']}/{model}"
    original_body = payload(question, model)
    original_fingerprint = request_fingerprint(original_body)
    max_output = original_body["max_tokens"]
    expected_fingerprint = original_fingerprint
    repair_cap = response.get("retry_max_tokens")
    repair_variant = response.get("retry_protocol")
    if repair_cap is not None:
        if (model != RETRY_MODEL or type(repair_cap) is not int
                or not max_output < repair_cap <= RETRY_MAX_TOKENS
                or repair_variant not in RETRY_VARIANTS
                or response.get("original_request_sha256") != original_fingerprint):
            raise ValueError(f"Unrecognized parsing repair provenance: {location}.")
        max_output = output_allowance(repair_variant)
        expected_fingerprint = request_fingerprint(retry_payload(question, model, repair_cap, variant=repair_variant))
    elif "original_request_sha256" in response or repair_variant is not None:
        raise ValueError(f"Parsing repair cap is missing: {location}.")
    if response["request_sha256"] != expected_fingerprint:
        raise ValueError(f"Request fingerprint does not match its declared protocol: {location}.")

    usage = response["usage"]
    if response["status"] == "refused":
        if (repair_cap is not None or response["http_status"] != 451 or usage is not None
                or response["answer"] is not None or response["parsed"] is not False or response["correct"] != 0
                or response["estimated_micro_cny"] is not None):
            raise ValueError(f"Invalid historical API refusal: {location}.")
        return

    answer = response["answer"]
    if (response["status"] != "ok" or response["parsed"] is not True or not isinstance(answer, str)
            or len(answer) != 1 or answer not in "ABCDEFGHIJ"[:question["options"]]
            or type(response["correct"]) is not int or response["correct"] != int(answer == gold)):
        raise ValueError(f"No valid scored answer is available: {location}.")
    if not isinstance(usage, dict):
        raise ValueError(f"Parsed answer has no usage record: {location}.")
    inp, out, total = (usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if (any(type(value) is not int or value < 0 for value in (inp, out, total))
            or not 0 < total == inp + out or out > max_output
            or response["estimated_micro_cny"] != cost(model, inp, out)):
        raise ValueError(f"Invalid usage or nominal cost: {location}.")

def load_split(split, plan, *, frozen_sha256=None):
    expected = plan["splits"][split]["sha256"]
    questions = checked_rows(DATA / f"{split}.jsonl", expected, COUNTS[split])
    index = read_json(SCORED / f"{split}_manifest.json")
    if (index["rows"], index["public_sha256"]) != (COUNTS[split], expected):
        raise ValueError(f"Scored split declares a different question list: {split}.")
    if split == "test" and (frozen_sha256 is None or index.get("frozen_sha256") != frozen_sha256):
        raise ValueError("The repaired test export is not tied to this policy freeze.")
    scored = checked_rows(SCORED / f"{split}.jsonl", index["sha256"], COUNTS[split])
    models = plan["model_order"]
    for question, record in zip(questions, scored, strict=True):
        qid = question["id"]
        if any(question[key] != record[key] for key in PUBLIC_FIELDS) or set(record["responses"]) != set(models):
            raise ValueError(f"Unexpected question or response array in {split}/{qid}.")
        gold = record["gold_answer"]
        if not isinstance(gold, str) or len(gold) != 1 or gold not in "ABCDEFGHIJ"[:question["options"]]:
            raise ValueError(f"Unexpected answer key in {split}/{qid}.")
        for model, response in record["responses"].items():
            validate_response(question, gold, model, response, split)
    return scored, index["sha256"]

def rank(methods):
    return sorted(methods, key=lambda name: (-methods[name]["correct"], methods[name]["tokens_charged"], name))

def save_json(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()
