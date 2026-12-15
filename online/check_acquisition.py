"""Verify the frozen expansion plan and build one request per model without sending it."""

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    sys.path.insert(0, str(ROOT / "outputs/online_expanded_4000"))
    from acquire import read_plan
    from plan import read_json, shared

    shared.HANDOFF = ROOT / "acquisition_protocol"
    plan, questions, cache = read_plan()
    policy = read_json(shared.HANDOFF / "frozen_policy/protocol.json")
    payload, _, _, _, retry_model, variants, cap, retry_payload = shared.source_functions(policy)
    models = [model for config in plan["groups"].values() for model in config["models"]]
    reused = sum(len(answers) for answers in cache.values())
    missing = sum(model not in cache.get(question["id"], {}) for question in questions for model in models)
    assert len(set(models)) == 9
    assert reused == plan["reused_attempts"] and missing == plan["planned_api_calls"]
    for model in models:
        q = next(row for row in questions if model not in cache.get(row["id"], {}))
        request = payload(q, model)
        assert request["model"] == model and request["messages"] and request["max_tokens"] > 0
    q = next(row for row in questions if retry_model not in cache.get(row["id"], {}))
    for variant in variants:
        request = retry_payload(q, retry_model, cap, variant=variant)
        assert request["model"] == retry_model and request["messages"]
    print(f"PASS: {len(questions)} frozen questions, split counts {Counter(q['split'] for q in questions)}")
    print(f"PASS: {reused} reused scores, {missing} new requests in plan, {len(models)} model payloads checked")


if __name__ == "__main__":
    main()
