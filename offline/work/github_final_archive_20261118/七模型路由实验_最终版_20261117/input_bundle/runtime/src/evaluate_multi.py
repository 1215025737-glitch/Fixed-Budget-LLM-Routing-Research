"""Evaluate a policy on a shared episode manifest with offline rewards."""

import argparse
from collections import Counter
from contextlib import suppress
import csv
import json
from pathlib import Path
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    # Support direct invocation from the project root as well as python -m.
    sys.path.insert(0, str(ROOT))

from interfaces.contracts import Policy, PolicyInfo
from src.multi_model_env import MultiModelBudgetEnv, make_policy_info
from tools.protocol_lib import digest, validate_config


DEFAULT_CONFIG = ROOT / "config_frozen.json"
DEFAULT_PROTOCOL = ROOT / "artifacts" / "protocol"
EPISODE_SEED_STRIDE = 1_000_003


def _read_protocol_files(config_path, protocol_dir, split):
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported frozen manifest split: {split!r}")
    config_bytes = Path(config_path).read_bytes()
    protocol_dir = Path(protocol_dir)
    protocol_bytes = (protocol_dir / "protocol_manifest.json").read_bytes()
    manifest_name = f"{split}_episodes.json"
    manifest_bytes = (protocol_dir / manifest_name).read_bytes()
    hashes = {
        "config_sha256": digest(config_bytes),
        "protocol_sha256": digest(protocol_bytes),
        "manifest_sha256": digest(manifest_bytes),
    }
    protocol = json.loads(protocol_bytes)
    manifest = json.loads(manifest_bytes)
    if hashes["config_sha256"] != protocol["config_sha256"]:
        raise ValueError("Config SHA-256 differs from the protocol")
    if hashes["manifest_sha256"] != protocol["files"][manifest_name]:
        raise ValueError(f"{manifest_name} SHA-256 differs from the protocol")
    if manifest["split"] != split or manifest["source_sha256"] != protocol["source_sha256"][split]:
        raise ValueError(f"{manifest_name} does not match the frozen data split")
    return json.loads(config_bytes), manifest, hashes


def load_validation_inputs(config_path=DEFAULT_CONFIG, protocol_dir=DEFAULT_PROTOCOL):
    """Load the verified config, ordered validation manifest and val-only record index."""
    config, manifest, _ = _read_protocol_files(config_path, protocol_dir, "val")
    validate_config(config)
    data = (ROOT / "data" / "val.jsonl").read_bytes()
    if digest(data) != manifest["source_sha256"]:
        raise ValueError("Validation data SHA-256 differs from the manifest")
    records_by_id = {}
    for line in data.decode("utf-8-sig").splitlines():
        if line.strip():
            record = json.loads(line)
            sample_id = str(record["sample_id"])
            if sample_id in records_by_id:
                raise ValueError(f"Duplicate validation sample ID: {sample_id}")
            records_by_id[sample_id] = record
    return records_by_id, manifest, config


def evaluate_policy(
    records_by_id: Mapping[str, Mapping[str, Any]],
    episode_manifest: Mapping[str, Any],
    config: Mapping[str, Any],
    policy: Policy,
    policy_seed: int | None,
    output_dir: str | Path | None,
    method_name: str,
    training_seed: int | None = None,
    checkpoint_path: str | Path | None = None,
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    protocol_dir: str | Path = DEFAULT_PROTOCOL,
) -> list[dict[str, Any]]:
    """Run one policy in manifest order and return one result dict per episode.

    Pass a new output_dir to write CSV, JSONL and a run record.
    Pass None for metrics only, for example while selecting a checkpoint.
    Logged runs match the supplied config and manifest against protocol files.
    """
    if method_name not in (*config["required_baselines"], "dqn"):
        raise ValueError(f"Unknown evaluation method: {method_name!r}")
    if policy_seed is not None and (type(policy_seed) is not int or policy_seed < 0):
        raise ValueError("Policy seed must be a nonnegative Python int or None")

    destination = None if output_dir is None else Path(output_dir)
    split = episode_manifest["split"]
    hashes: dict[str, str | None] = {
        "config_sha256": None,
        "protocol_sha256": None,
        "manifest_sha256": None,
    }
    if destination is not None:
        if destination.exists():
            raise FileExistsError(f"Evaluation output already exists: {destination}")
        saved_config, saved_manifest, hashes = _read_protocol_files(config_path, protocol_dir, split)
        if config != saved_config or episode_manifest != saved_manifest:
            raise ValueError("Supplied config or manifest differs from the frozen files")
    hashes["checkpoint_sha256"] = (
        None if checkpoint_path is None else digest(Path(checkpoint_path).read_bytes())
    )

    episodes = episode_manifest["episodes"]
    if not episodes:
        raise ValueError("Episode manifest is empty")
    metadata = {
        "method": method_name,
        "training_seed": training_seed,
        "policy_seed": policy_seed,
    }
    summary_fields = {
        "method": method_name,
        **hashes,
        "training_seed": training_seed,
        "policy_seed": policy_seed,
    }
    results = []
    traces = []
    base_seed = 0 if policy_seed is None else policy_seed
    seen_episodes = set()

    for index, episode in enumerate(episodes):
        episode_id = episode["episode_id"]
        if episode_id in seen_episodes:
            raise ValueError(f"Duplicate episode ID: {episode_id}")
        seen_episodes.add(episode_id)
        sample_ids = episode["sample_ids"]
        request_count = len(sample_ids)
        if request_count != config["episode_length"]:
            raise ValueError(f"{episode_id}: unexpected request count {request_count}")
        try:
            records = [records_by_id[sample_id] for sample_id in sample_ids]
        except KeyError as exc:
            raise ValueError(f"{episode_id}: sample ID {exc.args[0]!r} is missing") from exc
        env = MultiModelBudgetEnv(records, config["models"], config["costs"], config["budget"])
        policy.reset(seed=base_seed * EPISODE_SEED_STRIDE + index)
        obs, info = env.reset()
        for request_index in range(request_count):
            action = policy.act(obs, make_policy_info(info))
            try:
                obs, _, terminated, truncated, info = env.step(action)
            except ValueError as exc:
                raise ValueError(f"{episode_id} request {request_index}: {exc}") from exc
            if truncated or terminated != (request_index == request_count - 1):
                raise RuntimeError(f"{episode_id}: episode boundary differs from the manifest")
            if destination is not None:
                traces.append({
                    **metadata,
                    "episode_id": episode_id,
                    **info["last_step"],
                    "remaining_requests_after": info["remaining_requests"],
                })

        action_counts = Counter(step["action_index"] for step in env.ledger)
        skip_count = action_counts[env.skip_action]
        answered = request_count - skip_count
        reward = info["total_reward"]
        spent = sum(step["cost"] for step in env.ledger)
        remaining_budget = info["remaining_budget"]
        if spent != config["budget"] - remaining_budget:
            raise RuntimeError(f"{episode_id}: ledger cost differs from the budget delta")
        results.append({
            **summary_fields,
            "episode_id": episode_id,
            "request_count": request_count,
            "total_reward": reward,
            "reward_per_request": reward / request_count,
            "spent_cost": spent,
            "remaining_budget": remaining_budget,
            "answered_count": answered,
            "coverage": answered / request_count,
            "score_per_answered": reward / answered if answered else None,
            "skip_count": skip_count,
            **{f"action_{action}_count": action_counts[action] for action in range(env.skip_action)},
        })

    if destination is not None:
        run = {
            **metadata,
            **hashes,
            "split": split,
            "episode_count": len(results),
            "episode_seed_rule": f"(policy_seed if supplied else 0) * {EPISODE_SEED_STRIDE} + episode_index",
        }
        _write_run(destination, results, traces, run)
    return results


def _write_run(destination, results, traces, run):
    destination.mkdir(parents=True, exist_ok=False)
    csv_path = destination / "episodes.csv"
    steps_path = destination / "steps.jsonl"
    run_path = destination / "run.json"
    try:
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        with steps_path.open("x", encoding="utf-8", newline="\n") as stream:
            for trace in traces:
                stream.write(json.dumps(trace, ensure_ascii=False, allow_nan=False) + "\n")
        # The run record is written last, after both data files close successfully.
        with run_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    except BaseException:
        for path in (run_path, steps_path, csv_path):
            with suppress(OSError):
                path.unlink(missing_ok=True)
        with suppress(OSError):
            destination.rmdir()
        raise


class _Fixed0Policy:
    """The stage 4 integration policy, using the fixed_0 action rule."""

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs, info: PolicyInfo) -> int:
        mask = info["action_mask"]
        return 0 if mask[0] else len(mask) - 1


def main():
    parser = argparse.ArgumentParser(description="Run the stage 4 fixed_0 validation example.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=("baselines",), default="baselines")
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "validation" / "fixed_0")
    args = parser.parse_args()

    try:
        records, manifest, config = load_validation_inputs(args.config)
        results = evaluate_policy(
            records, manifest, config, _Fixed0Policy(), None, args.output_dir, "fixed_0",
            config_path=args.config,
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(f"fixed_0: {len(results)} episodes, {sum(row['request_count'] for row in results)} requests")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
