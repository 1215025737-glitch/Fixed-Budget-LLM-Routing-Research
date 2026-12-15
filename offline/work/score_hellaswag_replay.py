import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


def load_rows(content):
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def index_scores(records):
    index = {}
    for record in records:
        sample_id = record["sample_id"]
        if sample_id in index:
            raise ValueError(f"Duplicate score record {sample_id}")
        scores = record["scores"]
        if any(type(score) not in (bool, int, float) or score not in (0, 1) for score in scores.values()):
            raise ValueError(f"Expected binary scores for {sample_id}")
        index[sample_id] = scores
    return index


def required_pairs(actions):
    return {(row["sample_id"], row["model_id"]) for row in actions if row["model_id"] is not None}


def missing_pairs(actions, scores):
    return required_pairs(actions) - {(sample_id, model) for sample_id, values in scores.items() for model in values}


def contrast_coefficients(actions):
    # Coefficients are scaled by three because each DQN uses three seeds.
    weights = {"classroom_dqn": (-1, -1), "updated_dqn": (1, 1),
               "classroom_length_rule": (3, 0), "updated_length_rule": (-3, 0)}
    by_pair = defaultdict(lambda: [0, 0])
    for row in actions:
        model = row["model_id"]
        if model is not None:
            key = row["episode_id"], row["sample_id"], model
            for i, weight in enumerate(weights[row["method"]]):
                by_pair[key][i] += weight
    return {key: values for key, values in by_pair.items() if any(values)}


def compare_differences(actions, scores):
    samples = defaultdict(set)
    for row in actions:
        samples[row["episode_id"]].add(row["sample_id"])
    differences = {episode: [0, 0] for episode in samples}
    for (episode, sid, model), weights in contrast_coefficients(actions).items():
        for i, weight in enumerate(weights):
            differences[episode][i] += weight * scores[sid][model]
    summaries = [paired_summary([100 * values[i] / (3 * len(samples[episode])) for episode, values in differences.items()]) for i in range(2)]
    return {"episodes": len(samples), "primary_change_in_gap_to_length_rule": summaries[0], "secondary_change_in_pure_dqn": summaries[1]}


def episode_scores(actions, scores):
    totals = defaultdict(int)
    lengths = defaultdict(int)
    for row in actions:
        key = row["method"], row["seed"], row["episode_id"]
        model = row["model_id"]
        totals[key] += 0 if model is None else scores[row["sample_id"]][model]
        lengths[key] += 1
    return {key: total / lengths[key] for key, total in totals.items()}


def paired_summary(differences):
    rng = random.Random(1337)
    draws = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(20000))
    return {"difference_pp": mean(differences), "paired_95_percent_bootstrap_interval_pp": [draws[500], draws[19499]]}


def compare_with_missing_scores(actions, scores):
    samples = defaultdict(set)
    for row in actions:
        samples[row["episode_id"]].add(row["sample_id"])
    coefficients = contrast_coefficients(actions)
    observed, lower, upper = [{episode: [0, 0] for episode in samples} for _ in range(3)]
    missing = defaultdict(int)
    for (episode, sid, model), weights in coefficients.items():
        score = scores.get(sid, {}).get(model)
        if score is None:
            missing[model] += 1
        for i, weight in enumerate(weights):
            if score is not None:
                observed[episode][i] += weight * score
            else:
                lower[episode][i] += min(0, weight)
                upper[episode][i] += max(0, weight)
    out = {"episodes": len(samples), "scored_required_pairs": len(coefficients) - sum(missing.values()),
           "missing_required_pairs": sum(missing.values()), "missing_pairs_by_model": dict(missing)}
    for i, label in enumerate(("primary_change_in_gap_to_length_rule", "secondary_change_in_pure_dqn")):
        observed_pp = [100 * observed[e][i] / (3 * len(samples[e])) for e in samples]
        minimum_pp = [100 * (observed[e][i] + lower[e][i]) / (3 * len(samples[e])) for e in samples]
        maximum_pp = [100 * (observed[e][i] + upper[e][i]) / (3 * len(samples[e])) for e in samples]
        low_summary, high_summary = paired_summary(minimum_pp), paired_summary(maximum_pp)
        out[label] = {"scored_pairs_contribution_pp": mean(observed_pp),
                      "complete_sample_effect_bounds_pp": [mean(minimum_pp), mean(maximum_pp)],
                      "envelope_of_paired_95_percent_bootstrap_intervals_pp": [low_summary["paired_95_percent_bootstrap_interval_pp"][0],
                                                                             high_summary["paired_95_percent_bootstrap_interval_pp"][1]]}
    return out


def compare(actions, scores):
    per_seed = episode_scores(actions, scores)
    by_method = defaultdict(lambda: defaultdict(list))
    for (method, _, episode), accuracy in per_seed.items():
        by_method[method][episode].append(accuracy)
    acc = {method: {episode: mean(values) for episode, values in episodes.items()} for method, episodes in by_method.items()}
    report, after = acc["classroom_dqn"], acc["updated_dqn"]
    report_rule, after_rule = acc["classroom_length_rule"], acc["updated_length_rule"]
    if not report.keys() == after.keys() == report_rule.keys() == after_rule.keys():
        raise ValueError("The four strategies must cover the same episodes")
    changes = [100 * ((after[e] - after_rule[e]) - (report[e] - report_rule[e])) for e in report]
    dqn_change = [100 * (after[e] - report[e]) for e in report]
    return {"episodes": len(report), "strategy_accuracy_percent": {m: 100 * mean(episodes.values()) for m, episodes in acc.items()},
            "primary_change_in_gap_to_length_rule": paired_summary(changes), "secondary_change_in_pure_dqn": paired_summary(dqn_change)}


def main():
    parser = argparse.ArgumentParser(description="Join observed binary model scores to the frozen experiment 1 actions.")
    parser.add_argument("plan_zip", type=Path)
    parser.add_argument("scores_jsonl", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--differences-only", action="store_true", help="Compute both paired differences from the shorter collection list.")
    modes.add_argument("--bound-missing", action="store_true", help="Report effect bounds and bootstrap envelopes allowing each missing score to be 0 or 1.")
    args = parser.parse_args()
    with ZipFile(args.plan_zip) as bundle:
        actions = load_rows(bundle.read("planned_actions.jsonl"))
    scores = index_scores(load_rows(args.scores_jsonl.read_text(encoding="utf-8-sig")))
    if args.bound_missing:
        print(json.dumps(compare_with_missing_scores(actions, scores), indent=2))
        return
    if args.differences_only:
        missing = {(sid, model) for _, sid, model in contrast_coefficients(actions) if model not in scores.get(sid, {})}
    else:
        missing = missing_pairs(actions, scores)
    if missing:
        raise SystemExit(f"Missing {len(missing)} required question/model scores; no accuracy computed.")
    result = compare_differences(actions, scores) if args.differences_only else compare(actions, scores)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
