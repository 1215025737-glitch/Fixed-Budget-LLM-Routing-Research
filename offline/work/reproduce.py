"""Run portable fixed-policy evaluations from the handoff directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
CLASSROOM = ROOT / "work/github_final_archive_20261118/七模型路由实验_最终版_20261117"


def run(path, *args, cwd):
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(path), *map(str, args)], cwd=cwd, check=True)


def classroom():
    run(CLASSROOM / "verify_final.py", cwd=CLASSROOM)
    parent = ROOT / ".repro_scratch"
    parent.mkdir(exist_ok=True)
    scratch = Path(mkdtemp(prefix="classroom_", dir=parent))
    shutil.copytree(CLASSROOM, scratch, dirs_exist_ok=True)
    tuned = scratch / "text_routing_tuned_test"
    run(Path("text_routing_tuned_test/score_search.py"), "test", "--package", "input_bundle", "--repo", "v5_reference", cwd=scratch)
    expected = tuned / "recorded_test"
    actual = tuned / "test"
    for filename in ("methods.csv", "episodes.csv", "steps.jsonl"):
        assert (expected / filename).read_bytes() == (actual / filename).read_bytes(), filename
    old, new = (json.loads((folder / "predictions.json").read_bytes()) for folder in (expected, actual))
    assert old.keys() == new.keys() and all(old[f].keys() == new[f].keys() for f in old)
    delta = max(abs(a - b) for family in old for sid in old[family]
                for a, b in zip(old[family][sid], new[family][sid], strict=True))
    assert delta < 1e-12
    expected_run, actual_run = (json.loads((folder / "run.json").read_bytes()) for folder in (expected, actual))
    for record in (expected_run, actual_run):
        record.pop("test_prediction_sha256")
    assert expected_run == actual_run
    print(f"Original 16 methods match all decisions and scores. Max probability difference: {delta:.3g}", flush=True)

    supplement = scratch / "text_guided_supplement"
    source = (supplement / "text_guided_dqn.py").read_text(encoding="utf-8")
    original_check = 'assert predictions == read(source / "recorded_test/predictions.json")["text"]'
    portable_check = (
        'expected_predictions = read(source / "recorded_test/predictions.json")["text"]\n'
        '    assert predictions.keys() == expected_predictions.keys()\n'
        '    assert max(abs(a - b) for sid in predictions\n'
        '               for a, b in zip(predictions[sid], expected_predictions[sid], strict=True)) < 1e-12'
    )
    assert source.count(original_check) == 1
    script = supplement / "portable_text_guided_dqn.py"
    script.write_text(source.replace(original_check, portable_check), encoding="utf-8")
    out = scratch / "reproduction_outputs/text_guided"
    out.parent.mkdir()
    for step in ("freeze", "test"):
        run(script, step, "--bundle", ".", "--output", out.relative_to(scratch), cwd=scratch)
    archived = supplement / "recorded_B"
    selection, got_selection = (json.loads((p / "frozen_text_guided_selection.json").read_bytes()) for p in (archived, out))
    for key in ("candidates", "validation_text_rule_baseline", "winner"):
        assert selection[key] == got_selection[key], key
    score, got_score = (json.loads((p / "test_summary.json").read_bytes()) for p in (archived, out))
    for key in ("result", "comparisons_with_B_recorded_results"):
        assert score[key] == got_score[key], key
    assert (archived / "test_steps.jsonl").read_bytes() == (out / "test_steps.jsonl").read_bytes()
    print("All 17 classroom methods match the archived scores and all 62,000 decisions.")


def cross_task():
    from plan_hellaswag_experiment_one import Replay
    from replay_hellaswag_policies_cross_task import evaluate
    from score_hellaswag_replay import load_rows
    import pandas as pd

    with ZipFile(next(OUTPUTS.glob("HellaSwag_3000_*.zip"))) as source:
        plan = json.loads(source.read("experiment_manifest.json"))
    with ZipFile(OUTPUTS / "RouterBench_跨任务复核结果.zip") as source:
        protocol = json.loads(source.read("frozen_protocol.json"))
        archived = load_rows(source.read("episode_scores.jsonl"))
    records = load_rows((ROOT / "data/routerbench_cross_task_frozen.jsonl").read_bytes())
    id_map = {row["sample_id"]: row for row in records}
    tasks = {}
    for name, task in protocol["tasks"].items():
        tasks[name] = {"episodes": task["episodes"], "records": [
            {"sample_id": sid, "question": id_map[sid]["question"]}
            for episode in task["episodes"] for sid in episode["sample_ids"]
        ]}
    score_frame = pd.DataFrame([{"sample_id": row["sample_id"], **row["scores"]} for row in records])
    _, replayed = evaluate(score_frame, Replay(ROOT, plan), tasks)
    assert replayed == archived
    print(f"Reproduced {len(replayed)} WinoGrande and ARC-Challenge episode scores.")


def mmlu():
    # The historical scripts create files relative to the working directory.
    scratch = ROOT / ".repro_scratch"
    (scratch / "work").mkdir(parents=True, exist_ok=True)
    (scratch / "outputs").mkdir(exist_ok=True)
    bundles = (
        ("replay_frozen_policies_mmlu.py", "RouterBench_MMLU_3000跨任务复核结果.zip", ("episode_scores.jsonl",)),
        ("replay_hybrids_mmlu.py", "RouterBench_MMLU_混合规则复核结果.zip", ("episode_scores.jsonl",)),
        ("complete_mmlu_followup_contrasts.py", "RouterBench_MMLU_三项补充对照结果.zip",
         ("controlled_gamma_episode_scores.jsonl", "hybrid_episode_scores.jsonl")),
    )
    for name in ("HellaSwag_3000_独立确认题单.zip", "RouterBench_MMLU_3000候选题及七模型评分.zip"):
        shutil.copyfile(OUTPUTS / name, scratch / "outputs" / name)
    for script, name, members in bundles:
        run(ROOT / "work" / script, ROOT, cwd=scratch)
        with ZipFile(OUTPUTS / name) as recorded, ZipFile(scratch / "outputs" / name) as generated:
            for member in members:
                recorded_rows = [json.loads(row) for row in recorded.read(member).splitlines()]
                generated_rows = [json.loads(row) for row in generated.read(member).splitlines()]
                assert sorted(recorded_rows, key=lambda row: (row["method"], str(row["seed"]), row["episode_id"])) == sorted(
                    generated_rows, key=lambda row: (row["method"], str(row["seed"]), row["episode_id"])
                ), f"Different episode scores: {name}/{member}"
    print("All MMLU fixed-policy scores matched the handoff.")


def update():
    # A scratch workspace preserves the relative paths expected by the original runner.
    scratch = ROOT / ".repro_scratch"
    scripts = scratch / "work"
    scripts.mkdir(parents=True, exist_ok=True)
    run_name = "预算300_gamma099_严格从头重训17策略比较"

    reference = OUTPUTS / run_name
    result = scratch / "outputs" / run_name
    shutil.copytree(reference / "training_runs", result / "training_runs", dirs_exist_ok=True)
    run(ROOT / "work/retrain_and_rank_300_gamma_099.py", "--evaluate-only",
        "--output-name", result.resolve(), cwd=scratch)
    import csv
    from math import isclose

    def scores(path):
        with path.open(encoding="utf-8-sig", newline="") as source:
            return {(row["method"], row["seed"], row["episode_id"]): float(row["score"]) for row in csv.DictReader(source)}

    expected = scores(reference / "test_episode_results.csv")
    actual = scores(result / "test_episode_results.csv")
    assert actual.keys() == expected.keys() and all(isclose(v, expected[k], abs_tol=1e-10) for k, v in actual.items())
    print(f"Reproduced {len(actual)} updated HellaSwag episode scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "classroom", "updated", "cross-task", "mmlu"))
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.mode == "smoke":
        run(CLASSROOM / "verify_final.py", cwd=CLASSROOM)
        run(ROOT / "work/report_tables.py", cwd=ROOT)
        run(ROOT / "work/check_tables.py", cwd=ROOT)
    elif args.mode == "classroom":
        classroom()
    else:
        {"updated": update, "cross-task": cross_task, "mmlu": mmlu}[args.mode]()


if __name__ == "__main__":
    main()
