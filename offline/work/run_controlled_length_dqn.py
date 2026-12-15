"""Run a validation-only, same-environment length-input ablation of c00."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
from time import perf_counter


SEEDS = (0, 1, 2)
NEW_CANDIDATE = {"id": "c07", "family": "length", "lr": 0.001, "decay": 20_000}
PROVENANCE_FIELDS = (
    "base_code_commit", "base_config_sha256", "base_protocol_sha256",
    "extension_proposal_sha256", "validation_episode_manifest_sha256",
    "train", "val", "reserve_env_sha256",
)
RUNTIME_FIELDS = (
    "python", "python_executable", "torch", "numpy", "machine", "processor",
    "torch_threads", "torch_interop_threads", "mkldnn_enabled",
    "deterministic_algorithms_enabled", "torch_build_configuration",
)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def same_fields(left, right, fields):
    for name in fields:
        if left[name] != right[name]:
            raise RuntimeError(f"Controlled comparison failed for {name}")


def check_runtime(package, baseline):
    sys.path.insert(0, str(package / "runtime"))
    sys.path.insert(0, str(package))
    import torch
    from environment_info import collect_environment

    torch.set_num_threads(1)
    runtime = collect_environment()
    for run in baseline.values():
        same_fields(runtime, run["runtime"], RUNTIME_FIELDS)
    return {name: runtime[name] for name in ("python", "torch", "numpy", "torch_threads")}


def train_one(seed, stage, package, output):
    log = output / f"seed_{seed}.log"
    command = [
        sys.executable, "-X", "utf8", "-B", str(stage / "train_candidate.py"),
        "--package", str(package), "--candidate", NEW_CANDIDATE["id"],
        "--seed", str(seed), "--output", str(output / f"seed_{seed}"),
    ]
    with log.open("x", encoding="utf-8") as handle:
        subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
    run = read(output / f"seed_{seed}/run.json")
    print(f"Seed {seed} finished, including checkpoint validation", flush=True)
    return run


def check_and_compare(seed, text, length, baseline_dir, output):
    same_fields(text, length, PROVENANCE_FIELDS)
    same_fields(text["runtime"], length["runtime"], RUNTIME_FIELDS)
    same_fields(text, length, ("seed", "episodes", "env_steps", "gradient_steps", "device"))
    if length["candidate"] != NEW_CANDIDATE or length["test_data_read"]:
        raise RuntimeError("Unexpected candidate or data split")
    metadata = {"version", "scope", "feature_family"}
    for folder, run in ((baseline_dir, text), (output, length)):
        seed_dir = folder / f"seed_{seed}"
        for name, field in (("config.json", "config_sha256"), ("best.pt", "checkpoint_sha256")):
            if digest(seed_dir / name) != run[field]:
                raise RuntimeError(f"Artifact hash mismatch for seed {seed}: {name}")
        if not run["checkpoint_reload_matches_all_validation_episodes"] or run["test_data_read"]:
            raise RuntimeError(f"Validation evidence mismatch for seed {seed}")
    base_config = read(baseline_dir / f"seed_{seed}/config.json")
    new_config = read(output / f"seed_{seed}/config.json")
    if {k: v for k, v in base_config.items() if k not in metadata} != {
        k: v for k, v in new_config.items() if k not in metadata
    }:
        raise RuntimeError(f"Non-feature training settings changed for seed {seed}")

    baseline = text["best_development_validation"]
    candidate = length["best_development_validation"]
    if not 1 <= candidate["episode"] <= 500 or candidate["episode"] % 25 != 0:
        raise RuntimeError("Unexpected checkpoint episode")
    val_rows = [json.loads(line) for line in (output / f"seed_{seed}/validation.jsonl").read_bytes().splitlines()]
    selected = max(val_rows, key=lambda row: (
        row["mean_reward_per_request"], -row["mean_spent_cost"], -row["episode"],
    ))
    if len(val_rows) != 20 or selected["episode"] != candidate["episode"]:
        raise RuntimeError("Checkpoint was not the validation winner")
    return {
        "seed": seed,
        "text_checkpoint_episode": baseline["episode"],
        "length_checkpoint_episode": candidate["episode"],
        "text_score": baseline["mean_reward_per_request"],
        "length_score": candidate["mean_reward_per_request"],
        "length_minus_text": candidate["mean_reward_per_request"] - baseline["mean_reward_per_request"],
        "text_cost": baseline["mean_spent_cost"],
        "length_cost": candidate["mean_spent_cost"],
        "text_coverage": baseline["mean_coverage"],
        "length_coverage": candidate["mean_coverage"],
        "length_wall_seconds": length["wall_seconds_including_validation"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    archive, baseline_dir, output = args.archive.resolve(), args.baseline.resolve(), args.output.resolve()
    package = archive / "input_bundle"
    original = archive / "text_routing_tuned_test"
    baseline = {seed: read(baseline_dir / f"seed_{seed}/run.json") for seed in SEEDS}
    runtime = check_runtime(package, baseline)
    original_training = archive / "text_routing_reserve_dev/train_reserve_prediction_dqn.py"
    for seed, run in baseline.items():
        old_reference = read(archive / f"text_routing_reserve_dev/runs/seed_{seed}/run.json")
        same_fields(run, old_reference, PROVENANCE_FIELDS)
        if run["entrypoint_sha256"] != digest(original_training):
            raise RuntimeError("Local c00 did not use the archived training loop")
        if (run["episodes"], run["env_steps"], run["seed"]) != (500, 50_000, seed):
            raise RuntimeError("Local c00 training scope does not match the ablation")
        if run["reserve_env_sha256"] != digest(original / "reserve_prediction_env.py"):
            raise RuntimeError("Length candidate uses a different environment")

    feature_source = original / "features"
    provenance = read(feature_source / "provenance.json")
    for split in ("train", "val"):
        name = f"{split}_length.json"
        if digest(feature_source / name) != provenance["files"][name]:
            raise RuntimeError(f"Length feature hash mismatch: {name}")
    same_fields(baseline[0], provenance["provenance"], PROVENANCE_FIELDS[1:7])

    output.mkdir(parents=True, exist_ok=False)
    stage = output / "training_entrypoint"
    (stage / "features").mkdir(parents=True)
    for name in ("train_candidate.py", "reserve_prediction_env.py", "feature_input.py"):
        shutil.copyfile(original / name, stage / name)
    for name in ("train_length.json", "val_length.json", "provenance.json"):
        shutil.copyfile(feature_source / name, stage / "features" / name)
    plan = {
        "scope": "validation-only controlled c00 comparison, length input",
        "seeds": list(SEEDS),
        "episodes_per_seed": 500,
        "candidates": [NEW_CANDIDATE],
    }
    write(stage / "search_plan.json", plan)

    started = perf_counter()
    print(f"Verified local c00 controls. Starting three length-input runs ({args.workers} workers).", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {seed: pool.submit(train_one, seed, stage, package, output) for seed in SEEDS}
        length = {seed: jobs[seed].result() for seed in SEEDS}
    elapsed = perf_counter() - started

    rows = [check_and_compare(seed, baseline[seed], length[seed], baseline_dir, output) for seed in SEEDS]
    summary = {
        "experiment": plan,
        "compared_factor": "seven prediction features in the DQN state",
        "runtime": runtime,
        "local_text_c00_directory": str(baseline_dir),
        "local_text_run_sha256": {
            str(seed): digest(baseline_dir / f"seed_{seed}/run.json") for seed in SEEDS
        },
        "test_data_read": False,
        "training_and_validation_wall_seconds": elapsed,
        "same_environment_verified": True,
        "same_training_settings_except_feature_family_verified": True,
        "seeds": rows,
        "mean_text_score": mean(row["text_score"] for row in rows),
        "mean_length_score": mean(row["length_score"] for row in rows),
        "mean_length_minus_text": mean(row["length_minus_text"] for row in rows),
        "mean_text_cost": mean(row["text_cost"] for row in rows),
        "mean_length_cost": mean(row["length_cost"] for row in rows),
        "mean_text_coverage": mean(row["text_coverage"] for row in rows),
        "mean_length_coverage": mean(row["length_coverage"] for row in rows),
    }
    write(output / "comparison.json", summary)
    with (output / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Text {summary['mean_text_score']:.6f}; length {summary['mean_length_score']:.6f}", flush=True)


if __name__ == "__main__":
    main()
