"""Fit the archived DQN settings to the expanded development splits."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "results"
RUN = HERE / "experiments"
PROJECTS = {"six_token": "qwen-six-2000-token-final", "three_cny": "ladder-qwen25-pro-cny-final"}
METHODS = ("text_dqn", "feedback_dqn", "three_feature_dqn")
SPLITS = {"train": 2400, "val": 600, "test": 1000}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(data)
    return sha256(data).hexdigest()


def use_project(group):
    project = ROOT / PROJECTS[group]
    sys.path.insert(0, str(project))
    import run_experiment as base
    protocol = read(project / "protocol.json")
    manifest = read(DATA / group / "manifest.json")
    if list(protocol["models"]) != manifest["models"] or protocol["episode_length"] != manifest["episode_length"]:
        raise ValueError("Expanded dataset and archived model order/episode length differ")
    if (protocol.get("budget_per_episode_tokens", protocol.get("budget_per_episode_micro")) != manifest["budget"]
            or protocol["output_token_reservations"] != manifest["output_caps"]):
        raise ValueError("Expanded dataset budget differs from archive")
    return project, base, protocol, manifest


def load(group, manifest, split):
    path = DATA / group / f"{split}.jsonl"
    expected = manifest["splits"][split]
    if expected["rows"] != SPLITS[split] or digest(path) != expected["sha256"]:
        raise ValueError(f"Expanded data checksum mismatch: {split}")
    raw = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(raw) != SPLITS[split] or len({row["id"] for row in raw}) != len(raw):
        raise ValueError(f"Invalid split size or duplicate IDs: {split}")
    return raw


def replay_rows(group, raw, protocol, base):
    loader = base.make_token_rows if group == "six_token" else base.make_rows
    return list(loader(raw, protocol["output_token_reservations"], tuple(protocol["models"])))


def original_config(project, group, method):
    if method == "three_feature_dqn":
        path = ROOT / "outputs/在线实验_完整排名" / group / "three_feature_checkpoints/config.json"
    else:
        path = project / "artifacts/policies" / method / "config.json"
    return read(path)


def train(group):
    import torch
    from time import perf_counter

    if not torch.cuda.is_available():
        raise RuntimeError("The archived CUDA graph trainer requires CUDA")
    torch.set_num_threads(1)
    project, base, protocol, manifest = use_project(group)
    from gpu_dqn import train_gpu
    from predictors import predict_from_model, predict_probabilities, with_predictions
    from budgeted_bandit import fit_budgeted_bandits

    env = base.environment(protocol)
    raw_train, raw_val = (load(group, manifest, split) for split in ("train", "val"))
    if {x["id"] for x in raw_train} & {x["id"] for x in raw_val}:
        raise ValueError("Training and validation overlap")
    rows, validation = (replay_rows(group, raw, protocol, base) for raw in (raw_train, raw_val))
    out = RUN / group
    dev_hashes = {split: manifest["splits"][split]["sha256"] for split in ("train", "val")}
    original_dim = env.state_dim
    for method in METHODS:
        target = out / "policies" / method
        target.mkdir(parents=True, exist_ok=True)
        complete = target / "timing.json"
        if complete.exists() and read(target / "config.json")["dataset_sha256"] == dev_hashes:
            print(f"{group} {method} already fitted", flush=True)
            continue
        config = original_config(project, group, method)
        config.update(dataset_sha256=dev_hashes, device="cuda", device_name=torch.cuda.get_device_name(0),
                      torch_version=str(torch.__version__))
        training, val = rows, validation
        trainer = train_gpu
        if method == "text_dqn":
            predictor = target / "predictor.joblib"
            if group == "six_token":
                train_p, val_p = predict_probabilities(rows, validation, out=predictor)
                training, val = with_predictions(rows, train_p), with_predictions(validation, val_p)
                config["feature_predictor_sha256"] = digest(predictor)
            else:
                from tuning_features import potential_lines, prepare

                feature_dir = target / "feature_fit"
                feature_dir.mkdir(exist_ok=True)
                features = prepare(rows, validation, raw_train, raw_val, env.reference, feature_dir)
                training, val, source = features[config["features"]]
                shutil.copy2(source, predictor)
                config["predictor_sha256"] = digest(predictor)
                if "budget_potential" in config["dqn"]:
                    config["dqn"]["budget_potential"] = potential_lines(rows, env.reference)
        elif method == "feedback_dqn":
            zeros = [(0.0,) * env.skip]
            training, val = with_predictions(rows, zeros * len(rows)), with_predictions(
                validation, zeros * len(validation))
        else:
            sys.path.append(str(ROOT / "outputs/在线实验_完整排名"))
            from compare import source_gpu_trainer

            trainer = source_gpu_trainer(project, group, target)
        env.state_dim = config["state_dim"]
        config_sha = write(target / "config.json", config)
        started = perf_counter()
        print(f"{group} training {method}, {config['training_episodes_per_seed']} episodes × 3 seeds", flush=True)
        try:
            selected = trainer(env, training, val, config, config_sha, target)
        finally:
            env.state_dim = original_dim
        write(target / "selected.json", selected)
        write(complete, {"device": "cuda", "seconds": perf_counter() - started})
        print(f"{group} {method} training complete", flush=True)

    target = out / "policies/linucb"
    marker = target / "completed.json"
    if not marker.exists():
        started = perf_counter()
        print(f"{group} training Budgeted LinUCB", flush=True)
        prior = read(project / "artifacts/policies/linucb/bandit_training.json")
        episodes = len(next(iter(prior["training_by_seed"].values())))
        checks = next(iter(prior["validation_by_seed"].values()))
        interval = checks[0]["episode"]
        fit_budgeted_bandits(env, rows, validation, target, episodes=episodes,
                             validate_every=interval, seeds=protocol["seeds"])
        write(marker, {"dataset_sha256": dev_hashes, "seconds": perf_counter() - started})
    write(out / "trained.json", {"group": group, "dataset_sha256": dev_hashes,
                                  "source_protocol_sha256": digest(project / "protocol.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=PROJECTS)
    train(parser.parse_args().group)


if __name__ == "__main__":
    main()
