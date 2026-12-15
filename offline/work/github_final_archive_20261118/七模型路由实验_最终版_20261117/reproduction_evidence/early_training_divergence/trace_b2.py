"""Observe the original seed-0 CPU smoke run without changing its operators or RNG."""
import argparse
import csv
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(package):
    with (package / "文件清单_SHA256.csv").open(encoding="utf-8-sig", newline="") as stream:
        listing = list(csv.DictReader(stream))
    for row in listing:
        path = package / row["RelativePath"].replace("\\", "/")
        if path.stat().st_size != int(row["Length"]) or digest(path) != row["SHA256"].lower():
            raise ValueError(f"Package size or hash mismatch: {path}")
    return len(listing)


def tensor_record(tensor, include_values=False):
    value = tensor.detach().cpu().contiguous()
    raw = bytes(value.view(-1).view(dtype=__import__("torch").uint8).tolist())
    record = {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": sha256(raw).hexdigest()}
    if include_values:
        record["values"] = value.tolist()
    return record


def model_record(module, gradients=False):
    return {
        name: tensor_record(parameter.grad if gradients else parameter, name == "0.weight")
        for name, parameter in module.named_parameters()
        if not gradients or parameter.grad is not None
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve()
    output = args.output.resolve()
    checked = verify(package)
    sys.path[:0] = [str(package / "统一代码与数据"), str(package)]
    import torch
    import environment_info
    from src import dqn_agent, smoke_prediction_dqn, train_dqn
    from src.text_prediction_inputs import load_delivery

    config, train, val, manifest, provenance = load_delivery(package / "统一代码与数据", package / "预测输入")
    if config["train_seeds"][0] != 0 or config["dqn"]["smoke_episodes"] != 30:
        raise ValueError("Expected the original 30-episode, seed-0 experiment")

    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    env = environment_info.collect_environment()
    env["capture_note"] = "Inside the diagnostic process, with the smoke run's CPU intra-op thread setting."
    write(output / "environment.json", env)
    try:
        result = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, check=True,
                                encoding="utf-8", errors="replace")
    except subprocess.CalledProcessError:
        import importlib.metadata
        freeze = [f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()]
    else:
        import importlib.metadata
        freeze = []
        for line in result.stdout.splitlines():
            if " @ " in line:
                name = line.split(" @ ", 1)[0]
                line = f"{name}=={importlib.metadata.version(name)}"
            elif re.search(r"://|^-e ", line):
                line = "# Source reference omitted"
            freeze.append(line)
    (output / "pip_freeze.txt").write_text("\n".join(sorted(freeze)) + "\n", encoding="utf-8")

    original_agent = dqn_agent.DQNAgent
    original_episode = train_dqn.train_episode
    initial = {}
    observations = []
    sample_ids = []
    in_training = False
    episode_index = 0

    class ObservedAgent(original_agent):
        def __init__(self, *params, **kwargs):
            super().__init__(*params, **kwargs)
            self.observed = not initial
            self.last_q = None
            if not self.observed:
                return
            initial.update(parameters=model_record(self.online), target_parameters=model_record(self.target))
            self.sample_original = self.replay_rng.sample
            self.replay_rng.sample = self.capture_sample

        def q_values(self, obs):
            q = super().q_values(obs)
            if self.observed and in_training:
                self.last_q = q.tolist()
            return q

        def act(self, obs, action_mask, epsilon):
            if self.observed and in_training:
                self.last_q = None
            return super().act(obs, action_mask, epsilon)

        def capture_sample(self, replay, count):
            chosen = self.sample_original(replay, count)
            if self.env_steps in (1001, 1002):
                indices = {id(item): i for i, item in enumerate(replay)}
                ids = [indices[id(item)] for item in chosen]
                self.update_record["replay_indices_zero_based"] = ids
                self.update_record["batch"] = [
                    {"env_step": i + 1, "sample_id": sample_ids[i], **item._asdict()}
                    for i, item in zip(ids, chosen, strict=True)
                ]
            return chosen

        def learn(self):
            if not self.observed or self.env_steps not in (1001, 1002):
                return super().learn()
            probe = self.replay[-1].obs
            item = {"env_step": self.env_steps, "probe_obs": probe,
                    "probe_q_before": self.q_values(probe).tolist(),
                    "parameters_before": model_record(self.online)}
            self.update_record = item

            def training_q(label):
                def observe(_module, _args, value):
                    item[label] = tensor_record(value, include_values=True)
                return observe

            hooks = [
                self.online.register_forward_hook(training_q("online_batch_q")),
                self.target.register_forward_hook(training_q("target_batch_q")),
            ]
            try:
                update = super().learn()
            finally:
                for hook in hooks:
                    hook.remove()
            item.update(update)
            item.update(probe_q_after=self.q_values(probe).tolist(),
                        parameters_after=model_record(self.online), clipped_gradients=model_record(self.online, True))
            observations.append(item)
            return update

    with (output / "training_actions.jsonl").open("x", encoding="utf-8") as steps:
        @wraps(original_episode)
        def watch_episode(agent, env, loss_log):
            nonlocal in_training, episode_index
            original_step = env.step
            episode_index += 1

            def watch_step(action):
                value = original_step(action)
                last = env.ledger[-1]
                sample_ids.append(last["sample_id"])
                data = {
                    "env_step": agent.env_steps + 1, "episode": episode_index,
                    "epsilon": agent.epsilon(), "explored": agent.last_q is None,
                    "q_if_greedy": agent.last_q, **last,
                }
                steps.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
                return value

            env.step = watch_step
            in_training = True
            try:
                return original_episode(agent, env, loss_log)
            finally:
                in_training = False
                env.step = original_step

        dqn_agent.DQNAgent = ObservedAgent
        train_dqn.train_episode = watch_episode
        try:
            smoke_prediction_dqn.smoke(config, train, val, manifest, provenance, output / "run")
        finally:
            dqn_agent.DQNAgent = original_agent
            train_dqn.train_episode = original_episode
    if len(sample_ids) != 3000 or [item["env_step"] for item in observations] != [1001, 1002]:
        raise RuntimeError("Incomplete diagnostics")
    write(output / "early_updates.json", {"package_hashes_verified": checked, "initial": initial,
                                         "updates": observations})
    print(f"Recorded {len(sample_ids)} training actions and both early updates.")


if __name__ == "__main__":
    main()

