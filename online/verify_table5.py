"""Recompute report table 5 without network calls, PyTorch, or an API key."""

import csv
from decimal import Decimal
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence_llm_router"
DATA = ROOT / "outputs/online_expanded_4000/results"
PROJECTS = {"six_token": "qwen-six-2000-token-final", "three_cny": "ladder-qwen25-pro-cny-final"}
ROUTER = "siliconflow_llm_router"


def read(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def environment(group, config, budget):
    sys.path.insert(0, str(ROOT / PROJECTS[group]))
    try:
        replay = importlib.import_module("budget_replay")
    finally:
        sys.path.pop(0)
        for module in ("budget_replay", "protocol", "archived_request", "repair_protocol"):
            sys.modules.pop(module, None)
    caps, models = config["output_token_reservations"], tuple(config["models"])
    if group == "six_token":
        env = replay.TokenBudgetReplay(budget, config["reference_tokens"], caps, models)
        return env, replay.make_token_rows
    env = replay.BudgetReplay(budget, config["reference_micro"], caps, models)
    return env, replay.make_rows


def replay_journal(env, rows, decisions, usage, judge, rates):
    calls = set()
    correct_by_episode = []
    for start in range(0, len(decisions), env.episode_length):
        stop = start + env.episode_length
        episode = env.episode(rows[start:stop])
        correct = 0
        for position, decision in enumerate(decisions[start:stop]):
            _, state = episode.observe()
            assert decision["episode"] == start // env.episode_length and decision["position"] == position
            assert decision["id"] == rows[start + position].question["id"]
            assert decision["balance_before"] == episode.remaining
            allowed = tuple(decision["affordable_actions"])
            assert allowed == tuple(state["affordable"])
            action = decision["action"]
            call = decision["request_id"]
            if allowed:
                assert call and call not in calls
                record = usage[call]
                assert record["action"] == action and record["model"] == judge
                assert record["http_status"] == 200
                charge = sum(record[k] * rate for k, rate in zip(("input", "output"), rates, strict=True))
                assert charge == record["estimated_millionths_cny"]
                calls.add(call)
            else:
                assert call is None and action == env.skip
            assert decision["model"] == (env.models[action] if action != env.skip else None)
            result = episode.step(action)
            assert result == decision["reward"]
            assert episode.last_fee == decision[env.spend_key]
            assert episode.remaining == decision[env.balance_key] >= 0
            correct += result
        correct_by_episode.append(correct)
    assert calls == usage.keys()
    return correct_by_episode


def verify(group, frozen, summary, usage):
    evidence = EVIDENCE / group
    decisions = read(evidence / "decisions.json")
    settings = frozen["groups"][group]
    manifest = read(DATA / group / "manifest.json")
    assert manifest["source_files"]["test"]["sha256"] == settings["split_sha256"]
    config = read(ROOT / PROJECTS[group] / "protocol.json")
    assert config["models"] == settings["model_order"]
    env, make_rows = environment(group, config, settings["answer_model_budget"])
    assert env.budget == manifest["budget"] and env.episode_length == settings["episode_length"]
    raw = (DATA / group / "test.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == manifest["splits"]["test"]["sha256"]
    assert len(decisions) == summary["questions"] == 500
    assert len(usage) == summary["judge_calls"]
    records = [json.loads(line) for line in raw.splitlines()[:len(decisions)]]
    rows = list(make_rows(records, config["output_token_reservations"], tuple(config["models"])))
    rates = (frozen["estimated_uncached_input_cny_per_m"], frozen["estimated_uncached_output_cny_per_m"])
    episodes = replay_journal(env, rows, decisions, usage, frozen["judge"], rates)
    score = sum(episodes)
    fees = sum(row[env.spend_key] for row in decisions)
    priced = Decimal(sum(u["estimated_millionths_cny"] for u in usage.values())) / 10**6
    assert score == summary["correct"] and fees == summary[env.spend_key]
    assert priced == Decimal(str(summary["judge_cost_estimate_uncached_cny"]))

    ranking = read_csv(evidence / "ranking.csv")
    assert ranking == sorted(ranking, key=lambda r: (-Decimal(r["correct"]), Decimal(r[env.spend_key]), r["method"]))
    assert [int(r["rank"]) for r in ranking] == list(range(1, len(ranking) + 1))
    judge = next(row for row in ranking if row["method"] == ROUTER)
    assert int(judge["correct"]) == score and int(judge[env.spend_key]) == fees
    assert int(judge["rank"]) == summary["comparison"]["rank"] and len(ranking) == summary["comparison"]["total_policies"]
    top = ranking[0]
    assert {k: top[k] for k in ("method", "correct")} == summary["comparison"]["archived_top"]
    pairs = [row for row in read_csv(evidence / "paired_episodes.csv") if row["baseline"] == top["method"]]
    assert [int(row["episode"]) for row in pairs] == list(range(1, len(episodes) + 1))
    assert [int(row["judge_correct"]) for row in pairs] == episodes
    assert abs(sum(Decimal(row["baseline_mean_correct"]) for row in pairs) - Decimal(top["correct"])) < Decimal("0.000001")
    score_rank = 1 + sum(Decimal(row["correct"]) > score for row in ranking)
    return (f"{group}: {score}/500, score rank {score_rank}/{len(ranking)}, "
            f"cost tiebreak rank {judge['rank']}/{len(ranking)}, "
            f"{top['method']}={Decimal(top['correct']):.2f}, "
            f"judge fee {priced:.6f} CNY, 0 budget violations")


def main():
    frozen = read(EVIDENCE / "frozen.json")
    source = ROOT / "outputs/llm_router_benchmark/run.py"
    assert sha256(source.read_bytes()).hexdigest() == frozen["runner_sha256"]
    summary = read(EVIDENCE / "summary.json")["groups"]
    with (EVIDENCE / "usage_ledger.jsonl").open(encoding="utf-8") as stream:
        calls = {group: {} for group in PROJECTS}
        for line in stream:
            record = json.loads(line)
            rid = record["request_id"]
            group = rid.split("/", 1)[0]
            assert rid not in calls[group]
            calls[group][rid] = record
    for group in PROJECTS:
        print(verify(group, frozen, summary[group], calls[group]))


if __name__ == "__main__":
    main()
