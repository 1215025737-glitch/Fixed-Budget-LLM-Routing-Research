"""Three-model datasets, request format, and CNY accounting."""

from decimal import Decimal, ROUND_CEILING
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEEDS = (0, 1, 2)
MODELS = (
    "Pro/Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
)
SPLITS = {"train": 1200, "val": 300, "test": 500}
EPISODE_LENGTH = 50
TERMINAL = ("ok", "refused")
ALL_RATES = dict(zip(MODELS, (("0.35", "0.35"), ("0.70", "0.70"), ("1.26", "1.26")), strict=True))
PROMPT = ("Answer the multiple choice question. Return only a JSON object with the single key answer, "
          "whose value is the uppercase option letter. No explanation.")


def cost(model, inp, out):
    a,b = map(Decimal,ALL_RATES[model])
    return int((inp*a + out*b).to_integral_value(rounding=ROUND_CEILING))


def payload(q,m):
    request = {"model": m, "messages": [{"role":"system","content":PROMPT},
            {"role":"user","content":q["question"]+'\nReturn only {"answer":"<letter>"}.'}],
            "max_tokens":48, "temperature":0, "enable_thinking":False, "stream":False,
            "response_format":{"type":"json_object"}}
    return request

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def digest(path):
    return sha(path.read_bytes())

def read(path):
    return json.loads(path.read_bytes())

def read_plan():
    plan = read(DATA / "manifest.json")
    if (tuple(plan["model_order"]) != MODELS
            or plan["budget_mode"] != "cny" or set(plan["splits"]) != set(SPLITS)
            or any(plan["splits"][name]["rows"] != count for name, count in SPLITS.items())):
        raise ValueError("The experiment requires the frozen Qwen2.5 7B Pro/14B/32B model order and all 2,000 questions.")
    return plan

def load_rows(split, plan):
    path = DATA / f"{split}.jsonl"
    raw = path.read_bytes()
    index = plan["splits"][split]
    if sha(raw) != index["sha256"]:
        raise ValueError(f"Dataset hash changed: {split}")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != index["rows"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected counts or duplicate IDs: {split}")
    models = plan["model_order"]
    for row in rows:
        gold = row["gold_answer"]
        if len(gold) != 1 or gold not in "ABCDEFGHIJ"[:row["options"]] or set(row["responses"]) != set(models):
            raise ValueError(f"Question or response matrix mismatch: {split}/{row['id']}")
        for model, response in row["responses"].items():
            request = json.dumps(payload(row, model), sort_keys=True).encode()
            if (response["status"] not in TERMINAL or response["request_sha256"] != sha(request)
                    or response["correct"] != int(response["answer"] == gold)):
                raise ValueError(f"Edited request or score: {split}/{row['id']}/{model}")
            usage = response["usage"]
            if usage is None:
                if response["estimated_micro_cny"] is not None or response["correct"]:
                    raise ValueError(f"Unsupported response without use: {split}/{row['id']}/{model}")
                continue
            prompt, completion, total = (usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
            if (any(type(value) is not int or value < 0 for value in (prompt, completion, total))
                    or prompt + completion != total or total <= 0
                    or response["estimated_micro_cny"] != cost(model, prompt, completion)):
                raise ValueError(f"Inconsistent token and price data: {split}/{row['id']}/{model}")
    return rows

def no_overlap(*partitions):
    seen = set()
    for part in partitions:
        ids = {row["id"] for row in part}
        if ids & seen:
            raise ValueError("Train/validation/test question IDs must be disjoint.")
        seen.update(ids)

def budget_fields(env):
    return dict(budget_per_episode_micro=env.budget, budget_per_episode_cny=env.budget / 1e6,
                reference_micro=env.reference)
