"""Run all 18 configurations with the original validation protocol on one runtime."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from itertools import product
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
from time import perf_counter

from run_controlled_length_dqn import (
    NEW_CANDIDATE, PROVENANCE_FIELDS, RUNTIME_FIELDS, SEEDS,
    check_runtime, digest, read, same_fields, write,
)


def signature(candidate):
    return candidate["family"], candidate["lr"], candidate["decay"]


def build_plan(original):
    candidates = read(original / "search_plan.json")["candidates"] + [NEW_CANDIDATE]
    candidates += [
        {"id": "c08", "family": "blend", "lr": 0.001, "decay": 20_000},
        {"id": "c09", "family": "text", "lr": 0.001, "decay": 10_000},
    ]
    seen = {signature(c) for c in candidates}
    domain = list(product(("text", "length", "blend"), (0.001, 0.0003), (5_000, 10_000, 20_000)))
    for family, lr, decay in domain:
        if (family, lr, decay) in seen:
            continue
        candidates.append({"id": f"c{len(candidates):02d}", "family": family, "lr": lr, "decay": decay})
    if len(candidates) != 18 or set(map(signature, candidates)) != set(domain):
        raise RuntimeError("The planned configurations do not cover the intended grid")
    return {
        "scope": "validation-only 3 feature inputs by 2 learning rates by 3 decay lengths",
        "seeds": list(SEEDS),
        "episodes_per_seed": 500,
        "candidates": candidates,
    }


def prepare_entrypoint(output, original, package, baseline, plan):
    stage = output / "training_entrypoint"
    (stage / "features").mkdir(parents=True, exist_ok=True)
    for name in ("train_candidate.py", "reserve_prediction_env.py", "feature_input.py"):
        src, dest = original / name, stage / name
        if not dest.exists():
            shutil.copyfile(src, dest)
        if digest(dest) != digest(src):
            raise RuntimeError(f"Unexpected training entrypoint change: {name}")

    feature_source = original / "features"
    provenance = read(feature_source / "provenance.json")
    same_fields(baseline[0], provenance["provenance"], PROVENANCE_FIELDS[1:7])
    for name in ("train_length.json", "val_length.json", "provenance.json"):
        src, dest = feature_source / name, stage / "features" / name
        if name != "provenance.json" and digest(src) != provenance["files"][name]:
            raise RuntimeError(f"Unexpected length prediction data: {name}")
        if not dest.exists():
            shutil.copyfile(src, dest)
        if digest(dest) != digest(src):
            raise RuntimeError(f"Unexpected staged prediction data: {name}")
    search = stage / "search_plan.json"
    if not search.exists():
        write(search, plan)
    elif read(search) != plan:
        raise RuntimeError("The existing output directory belongs to a different search")

    if digest(stage / "reserve_prediction_env.py") != baseline[0]["reserve_env_sha256"]:
        raise RuntimeError("Training environment differs from the local c00 runs")
    base_code_commit = read(package / "package_manifest.json")["source_commit"]
    if baseline[0]["base_code_commit"] != base_code_commit:
        raise RuntimeError("Base code differs from the local c00 runs")
    return stage


def canonical_config(config):
    comparable = {k: v for k, v in config.items() if k not in {"version", "scope", "feature_family"}}
    comparable["dqn"] = {
        k: v for k, v in comparable["dqn"].items()
        if k not in {"learning_rate", "epsilon_decay_env_steps"}
    }
    return comparable


def validation_rank(row):
    return (row["mean_reward_per_request"], -row["mean_spent_cost"], -row["episode"])


def check_run(folder, candidate, seed, base_folder, base_run, stage):
    run = read(folder / "run.json")
    same_fields(base_run, run, PROVENANCE_FIELDS)
    same_fields(base_run["runtime"], run["runtime"], RUNTIME_FIELDS)
    same_fields(base_run, run, ("seed", "episodes", "env_steps", "gradient_steps", "device"))
    if (run["seed"], run["episodes"], run["env_steps"]) != (seed, 500, 50_000):
        raise RuntimeError(f"Unfinished training: {folder}")
    if run["test_data_read"] or not run["checkpoint_reload_matches_all_validation_episodes"]:
        raise RuntimeError(f"Unexpected test access or checkpoint mismatch: {folder}")
    config = read(folder / "config.json")
    if canonical_config(config) != canonical_config(read(base_folder / "config.json")):
        raise RuntimeError(f"Unexpected change outside the 3 grid settings: {folder}")
    actual_settings = (config.get("feature_family", "text"), config["dqn"]["learning_rate"],
                       config["dqn"]["epsilon_decay_env_steps"])
    if actual_settings != signature(candidate):
        raise RuntimeError(f"Unexpected grid settings: {folder}")
    if candidate["id"] != "c00":
        if run["candidate"] != candidate or run["entrypoint_sha256"] != digest(stage / "train_candidate.py"):
            raise RuntimeError(f"Unexpected trainer or candidate metadata: {folder}")
        if candidate["family"] != "text":
            if run["feature_provenance_sha256"] != digest(stage / "features/provenance.json"):
                raise RuntimeError(f"Unexpected feature provenance: {folder}")
    for filename, field in (("best.pt", "checkpoint_sha256"), ("config.json", "config_sha256")):
        if digest(folder / filename) != run[field]:
            raise RuntimeError(f"Artifact checksum mismatch: {folder / filename}")
    valid = [json.loads(line) for line in (folder / "validation.jsonl").read_bytes().splitlines()]
    best = max(valid, key=validation_rank)
    if [row["episode"] for row in valid] != list(range(25, 501, 25)):
        raise RuntimeError(f"Incomplete validation history: {folder}")
    if validation_rank(best) != validation_rank(run["best_development_validation"]):
        raise RuntimeError(f"Best checkpoint disagrees with the validation history: {folder}")
    return run


def train_one(candidate, seed, stage, package, output, local_sources, baseline_dir, baseline):
    cid = candidate["id"]
    folder = output / "runs" / cid / f"seed_{seed}"
    base_folder = baseline_dir / f"seed_{seed}"
    source = local_sources.get(cid)
    if (folder / "run.json").is_file():
        selected = folder
        reused = source is not None
    elif source is not None:
        original = source / f"seed_{seed}"
        check_run(original, candidate, seed, base_folder, baseline[seed], stage)
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("best.pt", "config.json", "loss.jsonl", "train.jsonl", "validation.jsonl", "run.json"):
            shutil.copyfile(original / name, folder / name)
        selected, reused = folder, True
    else:
        attempts = [folder, *sorted(folder.parent.glob(f"seed_{seed}_attempt_*"), reverse=True)]
        selected = next((p for p in attempts if (p / "run.json").is_file()), None)
        if selected is None:
            selected = folder
            attempt = 2
            while selected.exists() or selected.with_suffix(".log").exists():
                selected = folder.with_name(f"{folder.name}_attempt_{attempt:02d}")
                attempt += 1
            selected.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, "-X", "utf8", "-B", str(stage / "train_candidate.py"),
                "--package", str(package), "--candidate", cid, "--seed", str(seed),
                "--output", str(selected),
            ]
            with selected.with_suffix(".log").open("x", encoding="utf-8") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        reused = False
    run = check_run(selected, candidate, seed, base_folder, baseline[seed], stage)
    best = run["best_development_validation"]
    return {
        **candidate, "seed": seed, "checkpoint_episode": best["episode"],
        "score": best["mean_reward_per_request"], "mean_cost": best["mean_spent_cost"],
        "coverage": best["mean_coverage"], "wall_seconds": run["wall_seconds_including_validation"],
        "reused_local_run": reused, "run_directory": selected.relative_to(output).as_posix(),
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    scores = [row["score"] for row in rows]
    return {
        **{k: rows[0][k] for k in ("id", "family", "lr", "decay")},
        "validation_mean": mean(scores), "validation_sample_std": stdev(scores),
        "mean_cost": mean(row["mean_cost"] for row in rows),
        "mean_coverage": mean(row["coverage"] for row in rows),
        **{f"seed_{row['seed']}_score": row["score"] for row in rows},
        **{f"seed_{row['seed']}_checkpoint": row["checkpoint_episode"] for row in rows},
    }


def matched_comparisons(table):
    factors = ("family", "lr", "decay")
    rows = []
    for index, left in enumerate(table):
        for right in table[index + 1:]:
            changed = [factor for factor in factors if left[factor] != right[factor]]
            if len(changed) != 1:
                continue
            factor = changed[0]
            rows.append({
                "left_id": left["id"], "right_id": right["id"], "changed_setting": factor,
                "left_value": left[factor], "right_value": right[factor],
                **{f"held_{key}": left[key] for key in factors if key != factor},
                **{f"held_{key}": "" for key in factors if key == factor},
                "left_validation_mean": left["validation_mean"],
                "right_validation_mean": right["validation_mean"],
                "left_minus_right_pp": 100 * (left["validation_mean"] - right["validation_mean"]),
                **{f"seed_{seed}_difference_pp": 100 * (left[f"seed_{seed}_score"] - right[f"seed_{seed}_score"])
                   for seed in SEEDS},
            })
    ordered_fields = ("left_id", "right_id", "changed_setting", "left_value", "right_value",
                      "held_family", "held_lr", "held_decay", "left_validation_mean",
                      "right_validation_mean", "left_minus_right_pp", *(f"seed_{s}_difference_pp" for s in SEEDS))
    return [{field: row[field] for field in ordered_fields} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("length", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    archive, baseline_dir, output = args.archive.resolve(), args.baseline.resolve(), args.output.resolve()
    package = archive / "input_bundle"
    original = archive / "text_routing_tuned_test"
    baseline = {seed: read(baseline_dir / f"seed_{seed}/run.json") for seed in SEEDS}
    runtime = check_runtime(package, baseline)
    original_entrypoint = digest(archive / "text_routing_reserve_dev/train_reserve_prediction_dqn.py")
    for seed, run in baseline.items():
        if run["entrypoint_sha256"] != original_entrypoint:
            raise RuntimeError("Local c00 did not use the original training code")
        same_fields(run, read(archive / f"text_routing_reserve_dev/runs/seed_{seed}/run.json"), PROVENANCE_FIELDS)
    plan = build_plan(original)
    stage = prepare_entrypoint(output, original, package, baseline, plan)
    local = {"c00": baseline_dir, "c07": args.length.resolve()}
    by_id = {c["id"]: c for c in plan["candidates"]}

    results = {cid: [] for cid in by_id}
    for cid, source in local.items():
        for seed in SEEDS:
            results[cid].append(train_one(by_id[cid], seed, stage, package, output, local, baseline_dir, baseline))
        print(f"Verified and reused local {cid}: {aggregate(results[cid])['validation_mean']:.6f}", flush=True)

    order = ["c08", "c09", *(cid for cid in by_id if cid not in {*local, "c08", "c09"})]
    jobs = [(cid, seed) for cid in order for seed in SEEDS]
    print(f"Running {len(jobs)} seed jobs ({args.workers} CPU workers).", flush=True)
    start = perf_counter()
    failures = []
    done = sum(len(items) for items in results.values())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {
            pool.submit(train_one, by_id[cid], seed, stage, package, output, local, baseline_dir, baseline):
            (cid, seed) for cid, seed in jobs
        }
        for future in as_completed(pending):
            cid, seed = pending[future]
            try:
                row = future.result()
            except Exception as exc:
                failures.append({"id": cid, "seed": seed, "error": str(exc)})
                print(f"Failed {cid} seed {seed}: {exc}", flush=True)
                continue
            results[cid].append(row)
            done += 1
            print(f"{done}/54 {cid} seed {seed}: {row['score']:.4f} at ep {row['checkpoint_episode']}", flush=True)
            if len(results[cid]) == 3:
                print(f"Completed {cid}: validation mean {aggregate(results[cid])['validation_mean']:.6f}", flush=True)

    if failures:
        print(json.dumps({"failures": failures}, ensure_ascii=False), flush=True)
        raise RuntimeError("Some training jobs failed. Repair and rerun with the same output directory.")
    if done != 54:
        raise RuntimeError("The grid did not produce all 54 verified runs")
    rankings = sorted((aggregate(rows) for rows in results.values()),
                      key=lambda row: (-row["validation_mean"], row["mean_cost"], row["id"]))
    ranking_rows = [{"rank": i, **row} for i, row in enumerate(rankings, start=1)]
    comparisons = matched_comparisons(rankings)
    if len(comparisons) != 45:
        raise RuntimeError(f"Incomplete single-setting comparisons: {len(comparisons)}")
    summary = {
        "scope": plan["scope"], "runtime": runtime, "completed_configurations": len(rankings),
        "verified_seed_runs": done, "reused_local_configurations": list(local),
        "new_seed_jobs": len(jobs), "workers": args.workers, "wall_seconds": perf_counter() - start,
        "test_data_read": False, "winner": ranking_rows[0],
        "local_c00": next(row for row in ranking_rows if row["id"] == "c00"),
        "configurations": ranking_rows,
    }
    write_csv(output / "validation_ranking.csv", ranking_rows)
    write_csv(output / "seed_results.csv", [r for cid in sorted(results) for r in sorted(results[cid], key=lambda row: row["seed"])])
    write_csv(output / "matched_comparisons.csv", comparisons)
    write(output / "summary.json", summary)
    winner = summary["winner"]
    print(f"Grid completed. Winner: {winner['id']}, validation mean {winner['validation_mean']:.6f}", flush=True)


if __name__ == "__main__":
    main()
