"""Recompute the report contrasts from archived paired episode scores."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
from zipfile import ZipFile

from score_hellaswag_replay import load_rows, paired_summary

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
DEST = ROOT / "generated"
ARCHIVE = ROOT / "work/github_final_archive_20261118/七模型路由实验_最终版_20261117"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def means(rows):
    scores = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scores[row["method"]][row["episode_id"]].append(float(row["accuracy"]))
    return {name: {e: mean(vals) for e, vals in episodes.items()} for name, episodes in scores.items()}


def contrast(output, dataset, label, before, after):
    assert before.keys() == after.keys() and before
    summary = paired_summary([100 * (after[e] - before[e]) for e in sorted(before)])
    lo, hi = summary["paired_95_percent_bootstrap_interval_pp"]
    output.append({"dataset": dataset, "contrast": label, "episodes": len(before),
                   "difference_pp": summary["difference_pp"], "ci95_lo_pp": lo, "ci95_hi_pp": hi})


def gap(scores, first, second):
    assert scores[first].keys() == scores[second].keys()
    return {ep: value - scores[second][ep] for ep, value in scores[first].items()}


def history():
    old = ARCHIVE / "text_routing_tuned_test/recorded_test/episodes.csv"
    text_steps = ARCHIVE / "text_guided_supplement/recorded_B/test_steps.jsonl"
    rows = [{"method": row["method"], "episode_id": row["episode_id"], "accuracy": row["score"]}
            for row in csv_rows(old)]
    text = defaultdict(list)
    for row in load_rows(text_steps.read_bytes()):
        text[row["seed"], row["episode_id"]].append(row["reward"])
    assert len(text) == 60 and all(len(rewards) == 100 for rewards in text.values())
    rows.extend({"method": "text_hybrid", "episode_id": ep, "accuracy": mean(rewards)}
                for (_, ep), rewards in text.items())
    after = OUTPUT / "预算300_gamma099_严格从头重训17策略比较/test_episode_results.csv"
    rows.extend({"method": "new_" + row["method"], "episode_id": row["episode_id"], "accuracy": row["score"]}
                for row in csv_rows(after))
    scores = means(rows)
    assert len(scores["dqn_reserve_tuned"]) == 20
    out = []
    for prior, updated, label in (
        ("dqn_reserve_tuned", "dqn_reserve", "Pure DQN"),
        ("length_reserve_rule", "length_reserve_rule", "Length rule"),
        ("text_reserve_rule", "text_reserve_rule", "Text rule"),
        ("dqn_reserve_guided", "length_reserve_dqn", "Length hybrid"),
        ("text_hybrid", "text_reserve_dqn", "Text hybrid"),
    ):
        contrast(out, "HellaSwag historical", label, scores[prior], scores["new_" + updated])
    for old_hybrid, new_hybrid, rule, label in (
        ("dqn_reserve_tuned", "dqn_reserve", "length_reserve_rule", "Pure DQN vs length rule: change in gap"),
        ("dqn_reserve_guided", "length_reserve_dqn", "length_reserve_rule", "Length hybrid: change in added gain"),
        ("text_hybrid", "text_reserve_dqn", "text_reserve_rule", "Text hybrid: change in added gain"),
    ):
        contrast(out, "HellaSwag historical", label, gap(scores, old_hybrid, rule),
                 gap(scores, "new_" + new_hybrid, "new_" + rule))
    for family in ("text", "length"):
        contrast(out, "HellaSwag historical", f"Updated {family} hybrid vs updated {family} rule",
                 scores[f"new_{family}_reserve_rule"], scores[f"new_{family}_reserve_dqn"])
    val = OUTPUT / "十维DQN_折扣因子对照/validation_episodes.csv"
    gamma = means({"method": row["gamma"], "episode_id": row["episode_id"], "accuracy": float(row["correct"]) / 100}
                  for row in csv_rows(val) if row["budget"] == "300")
    contrast(out, "HellaSwag development", "Pure DQN: gamma 0.99 vs 1", gamma["1.0"], gamma["0.99"])
    return out


def read_zip(name, member):
    with ZipFile(OUTPUT / name) as archive:
        return archive.read(member)


def cross_task():
    out = []
    raw = read_zip("RouterBench_跨任务复核结果.zip", "episode_scores.jsonl")
    for task in ("winogrande", "arc-challenge", "mmlu"):
        rows = ([r for r in load_rows(raw) if r["dataset"] == task] if task != "mmlu"
                else load_rows(read_zip("RouterBench_MMLU_3000跨任务复核结果.zip", "episode_scores.jsonl")))
        s = means(rows)
        contrast(out, task, "Pure DQN", s["classroom_dqn"], s["updated_dqn"])
        contrast(out, task, "Pure DQN vs length rule: change in gap",
                 gap(s, "classroom_dqn", "classroom_length_rule"), gap(s, "updated_dqn", "updated_length_rule"))
    return out


def mmlu_followup():
    filename = "RouterBench_MMLU_三项补充对照结果.zip"
    s = means(load_rows(read_zip(filename, "hybrid_episode_scores.jsonl")))
    g = means(load_rows(read_zip(filename, "controlled_gamma_episode_scores.jsonl")))
    out = []
    contrast(out, "mmlu", "Length hybrid", s["classroom_length_hybrid"], s["updated_length_hybrid"])
    contrast(out, "mmlu", "Pure DQN: gamma 0.99 vs 1", g["controlled_gamma_1"], g["controlled_gamma_099"])
    contrast(out, "mmlu", "Updated text hybrid vs updated text rule", s["updated_text_rule"], s["updated_text_hybrid"])
    for family in ("length", "text"):
        contrast(out, "mmlu", f"{family.title()} hybrid: change in added gain",
                 gap(s, f"classroom_{family}_hybrid", f"classroom_{family}_rule"),
                 gap(s, f"updated_{family}_hybrid", f"updated_{family}_rule"))
    return out


def figure(rows):
    import matplotlib.pyplot as plt

    labels = [f"{r['dataset']} | {r['contrast']}" for r in rows]
    fig, ax = plt.subplots(figsize=(11, 0.36 * len(rows) + 1.75), layout="constrained")
    ax.axvline(0, color="#84939c", linestyle="--", linewidth=1)
    for i, r in enumerate(rows):
        low, point, high = r["ci95_lo_pp"], r["difference_pp"], r["ci95_hi_pp"]
        shade = "#11645d" if low > 0 or high < 0 else "#596b76"
        ax.errorbar(point, i, xerr=[[point - low], [high - point]], fmt="o", color=shade, capsize=3)
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired accuracy difference (percentage points), 95% episode bootstrap interval")
    ax.set_title("Fixed-budget routing | offline comparisons", loc="left")
    fig.savefig(DEST / "paired_contrasts.png", dpi=180)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Also generate the figure (needs matplotlib).")
    args = parser.parse_args()
    rows = history() + cross_task() + mmlu_followup()
    DEST.mkdir(exist_ok=True)
    with (DEST / "paired_contrasts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.plot:
        figure(rows)
    print(json.dumps({"contrasts": len(rows), "output": str(DEST)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
