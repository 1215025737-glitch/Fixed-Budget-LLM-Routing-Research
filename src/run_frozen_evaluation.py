"""Run the complete frozen validation or jointly approved final test matrix."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.baselines_multi import load_training_means, make_policy
from src.evaluate_multi import evaluate_policy
from src.summarize_results import (
    RANDOM_METHODS, a07_issues, audit_rows, expected_matrix, load_context, summarize, write_report,
)
from tools.protocol_lib import digest, load_json


CONFIG = "config_frozen.json"
PROTOCOL_DIR = "artifacts/protocol"
PROTOCOL = f"{PROTOCOL_DIR}/protocol_manifest.json"
TRAINING_MEANS = f"{PROTOCOL_DIR}/training_means.json"
TEST_MANIFEST = f"{PROTOCOL_DIR}/test_episodes.json"


def project_file(root, relative):
    requested = Path(relative)
    resolved = (root / requested).resolve()
    if requested.is_absolute() or not resolved.is_relative_to(root):
        raise ValueError(f"Plan path must stay inside the project: {relative}")
    return resolved


def require_a07(context, plan, checkpoints):
    approval = context["agreements"].get("final_test_A07", {})
    issues = a07_issues(context, {seed: entry["sha256"] for seed, entry in checkpoints.items()})
    if approval.get("mixture_weights_sha256") != plan["mixture_weights_sha256"]:
        issues.append("A07 mixture weights differ from the plan.")
    recorded_manifest = approval.get("test_manifest_sha256")
    if recorded_manifest is not None and recorded_manifest != context["manifest_sha256"]:
        issues.append("A07 test manifest differs from the protocol.")
    if issues:
        raise ValueError("Final test blocked by A07:\n- " + "\n- ".join(issues))


def load_split_records(data_bytes, manifest):
    records = {}
    for line in data_bytes.decode("utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            sample_id = str(row["sample_id"])
            if sample_id in records:
                raise ValueError(f"Duplicate {manifest['split']} sample ID: {sample_id}")
            records[sample_id] = row
    selected = {sample for episode in manifest["episodes"] for sample in episode["sample_ids"]}
    missing = selected - records.keys()
    if missing:
        raise ValueError(f"{manifest['split']} manifest sample ID not found: {min(missing)}")
    if len(records) != len(selected) + manifest["unused_rows"]:
        raise ValueError(f"{manifest['split']} manifest row count differs from data")
    return records


def preflight(root, split, plan_path):
    """Check provenance and resolve inputs before any policy or test scoring runs."""
    root = Path(root).resolve()
    context = load_context(root, split)
    config = context["config"]
    plan_bytes = Path(plan_path).read_bytes()
    plan = json.loads(plan_bytes)
    methods = config["required_baselines"] + ["dqn"]
    if plan["methods"] != methods or plan["expected_final_rows"] != len(expected_matrix(context)):
        raise ValueError("Plan methods or result count differ from the frozen matrix")
    if (plan["config_sha256"], plan["protocol_manifest_sha256"]) != (
        context["config_sha256"], context["protocol_sha256"]
    ):
        raise ValueError("Plan configuration or protocol SHA-256 differs")
    if plan["test_manifest_path"] != TEST_MANIFEST:
        raise ValueError("Plan must use the frozen test episode manifest")

    entries = plan["checkpoints"]
    checkpoints = {entry["training_seed"]: entry for entry in entries}
    if (
        any(type(entry["training_seed"]) is not int for entry in entries)
        or len(checkpoints) != len(entries)
        or set(checkpoints) != set(config["train_seeds"])
        or len({entry["path"] for entry in entries}) != len(entries)
        or len({entry["sha256"] for entry in entries}) != len(entries)
    ):
        raise ValueError("Plan must contain a distinct checkpoint for each frozen training seed")

    protocol = load_json(root / PROTOCOL)
    if plan["test_manifest_sha256"] != protocol["files"]["test_episodes.json"]:
        raise ValueError("Plan test manifest SHA-256 differs from the protocol")
    if split == "test":
        # Reject the pending plan before reading held-out score data or loading weights.
        require_a07(context, plan, checkpoints)

    manifest_rel = f"{PROTOCOL_DIR}/{split}_episodes.json"
    manifest = load_json(root / manifest_rel)
    data_rel = f"data/{split}.jsonl"
    mixture_rel = plan["mixture_weights_path"]
    required_hashes = {
        CONFIG: context["config_sha256"],
        PROTOCOL: context["protocol_sha256"],
        manifest_rel: context["manifest_sha256"],
        TEST_MANIFEST: plan["test_manifest_sha256"],
        TRAINING_MEANS: protocol["files"]["training_means.json"],
        data_rel: protocol["source_sha256"][split],
        mixture_rel: plan["mixture_weights_sha256"],
        **{entry["path"]: entry["sha256"] for entry in entries},
    }
    frozen_hashes = plan["frozen_file_hashes"]
    for relative, expected in required_hashes.items():
        if frozen_hashes.get(relative) != expected:
            raise ValueError(f"Plan SHA-256 is missing or inconsistent: {relative}")

    data_path = project_file(root, data_rel)
    held_out = (root / "data/test.jsonl").resolve()
    for relative, expected in frozen_hashes.items():
        path = project_file(root, relative)
        if path == data_path or (split == "val" and path == held_out):
            continue
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Frozen input SHA-256 differs: {relative}")

    data = data_path.read_bytes()
    if digest(data) != protocol["source_sha256"][split]:
        raise ValueError(f"{split} data SHA-256 differs from the frozen protocol")
    records = load_split_records(data, manifest)

    mixture = load_json(project_file(root, mixture_rel))
    mixture_fields = {
        "status": "selected_on_validation_only",
        "config_sha256": context["config_sha256"],
        "protocol_sha256": context["protocol_sha256"],
        "manifest_sha256": protocol["files"]["val_episodes.json"],
        **{field: config[field] for field in ("models", "costs", "budget")},
    }
    if any(mixture.get(field) != value for field, value in mixture_fields.items()):
        raise ValueError("Mixture provenance differs from the frozen validation selection")
    means = load_training_means(root / TRAINING_MEANS, config["models"])
    return context, manifest, records, plan, digest(plan_bytes), mixture["probabilities"], means


def run_matrix(root, split, plan_path, output=None, *, check_only=False):
    root = Path(root).resolve()
    destination = None if output is None else Path(output).resolve()
    if destination is not None and destination.exists():
        raise FileExistsError(f"Choose a new --output; this one exists: {destination}")
    if destination is None and not check_only:
        raise ValueError("--output is required for an evaluation run")

    context, manifest, records, plan, plan_hash, probabilities, means = preflight(root, split, plan_path)
    if check_only:
        print(f"CHECK ONLY: {split} inputs and {plan['expected_final_rows']} expected rows verified.")
        return

    import torch
    from src.dqn_agent import DQNAgent, GreedyDQNPolicy

    torch.set_num_threads(1)
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False,
    )
    code_commit = git.stdout.strip() if git.returncode == 0 else None
    if split == "test" and code_commit is None:
        raise ValueError("Cannot record the final runner Git commit; run inside the project checkout")
    config = context["config"]
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    inputs = {"config_path": root / CONFIG, "protocol_dir": root / PROTOCOL_DIR}
    for method in config["required_baselines"]:
        seeds = config["baseline_seeds"] if method in RANDOM_METHODS else [None]
        for seed in seeds:
            policy = make_policy(method, config, training_means=means, probabilities=probabilities)
            suffix = "deterministic" if seed is None else f"seed_{seed}"
            rows.extend(evaluate_policy(
                records, manifest, config, policy, seed,
                destination / "runs" / method / suffix, method, **inputs,
            ))

    for entry in plan["checkpoints"]:
        seed = entry["training_seed"]
        checkpoint = project_file(root, entry["path"])
        if torch.load(checkpoint, map_location="cpu", weights_only=True)["training_seed"] != seed:
            raise ValueError(f"Checkpoint training seed differs: {entry['path']}")
        agent = DQNAgent(config, config_sha256=context["config_sha256"], seed=seed, device="cpu")
        agent.load(checkpoint, config)
        rows.extend(evaluate_policy(
            records, manifest, config, GreedyDQNPolicy(agent), None,
            destination / "runs" / "dqn" / f"seed_{seed}", "dqn",
            training_seed=seed, checkpoint_path=checkpoint, **inputs,
        ))

    audit, grouped = audit_rows(rows, context, partial=False)
    combined = destination / "episodes.csv"
    with combined.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=context["fields"])
        writer.writeheader()
        writer.writerows(rows)
    audit["plan_sha256"] = plan_hash
    audit["input_csv_sha256"] = digest(combined.read_bytes())
    write_report(destination / "summary", audit, summarize(grouped, config))
    run = {
        "split": split, "rows": audit["rows"], "run_groups": audit["run_groups"],
        "plan_sha256": plan_hash, "source_commit": plan.get("source_commit"),
        "code_commit": code_commit, "runner_sha256": digest(Path(__file__).read_bytes()),
        "python_version": sys.version.split()[0], "torch_version": str(torch.__version__),
        "config_sha256": context["config_sha256"], "protocol_sha256": context["protocol_sha256"],
        "manifest_sha256": context["manifest_sha256"], "input_csv_sha256": audit["input_csv_sha256"],
    }
    (destination / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(f"{split}: {audit['rows']} rows, {audit['run_groups']} runs. Results: {destination}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        run_matrix(ROOT, args.split, args.plan, args.output, check_only=args.check_only)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
