"""Six-model text DQN follow-up. Run 'fit' before 'test'."""

import argparse
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from train import RUN, digest, load, read, replay_rows, use_project, write
from evaluate import summarize

GROUP = "six_token"
ORIGINAL = RUN / GROUP
OUT = ORIGINAL.parent.parent / "six_text_followup"
PROJECT, base, protocol, manifest = use_project(GROUP)

import gpu_dqn
from predictors import predict_from_model, predict_probabilities, with_predictions


def split_rows(split):
    return replay_rows(GROUP, load(GROUP, manifest, split), protocol, base)


def potential_table(rows, env):
    """Approximate the future fractional knapsack value using training data only."""
    costs = np.asarray([r.fees for r in rows], dtype=float)
    accuracy = np.mean([r.rewards for r in rows], axis=0)
    # The last call needs space for a reservation in excess of the eventual fee.
    slack = np.median(np.min([r.upper_costs for r in rows], axis=1) - costs.min(axis=1))
    available = np.maximum(np.arange(env.budget + 1) - slack, 0)
    count = np.arange(env.episode_length + 1)[:, None]
    table = np.full((len(count), len(available)), np.inf)
    for price in np.linspace(0, (accuracy / costs).max(), 81):
        surplus = np.maximum(0, (accuracy - price * costs).max(axis=1)).mean()
        table = np.minimum(table, price * available + count * surplus)
    table[0] = 0
    return table.astype(np.float32)


class ShapedReplay(gpu_dqn.CudaReplay):
    """The training reward changes by the potential difference. Evaluation uses raw rewards."""

    def __init__(self, env, rows, agents, config):
        assert config["dqn"]["gamma"] == 1
        self.phi = torch.as_tensor(potential_table(rows, env), device=agents[0].device)
        self.scale = config["reservation_scale"]
        super().__init__(env, rows, agents, config)

    def features(self, row, position):
        obs, mask = super().features(row, position)
        obs[:, -self.skip:] *= self.scale
        return obs, mask

    @torch.no_grad()
    def rollout(self):
        left = self.length - self.position
        before = self.phi[left, self.remaining]
        super().rollout()
        after = self.phi[left - 1, self.remaining]
        slot = self.steps.remainder(self.capacity).expand(self.n_seeds)
        self.reward[self.seed_index, slot] += after - before


class ScaledEnvironment(base.TokenBudgetReplay):
    def replay(self, rows, policy, seed=0):
        def scaled(obs, info, rng):
            state = obs[:-self.skip] + tuple(v * self.scale for v in obs[-self.skip:])
            return policy(state, info, rng)
        return super().replay(rows, scaled, seed)


def environment(scale):
    env = ScaledEnvironment(protocol["budget_per_episode_tokens"], protocol["reference_tokens"],
                            protocol["output_token_reservations"], tuple(protocol["models"]))
    env.scale = scale
    return env


def fit():
    OUT.mkdir(exist_ok=True)
    train, val = split_rows("train"), split_rows("val")
    assert not {r.question["id"] for r in train} & {r.question["id"] for r in val}
    predictor = OUT / "predictor.joblib"
    with threadpool_limits(limits=1):
        train_p, val_p = predict_probabilities(train, val, out=predictor)
    train, val = with_predictions(train, train_p), with_predictions(val, val_p)
    grid = [
        ("shaped", 1.0, False),
        ("scaled", 0.125, False),
        ("scaled_double", 0.125, True),
    ]
    source = ORIGINAL / "policies/text_dqn"
    baseline = read(source / "selected.json")
    scores = [dict(name="original", correct=baseline["correct"], tokens=baseline["tokens_charged"])]
    plan = dict(grid=grid, seeds=protocol["seeds"], selection="max mean correct, min tokens, then grid order",
                predictor_sha256=digest(predictor), script_sha256=digest(Path(__file__)),
                original_config_sha256=digest(source / "config.json"), splits=manifest["splits"])
    plan_hash = write(OUT / "plan.json", plan)
    for name, scale, double in grid:
        folder = OUT / name
        config = read(source / "config.json")
        config.update(reservation_scale=scale, feature_predictor_sha256=digest(predictor),
                      plan_sha256=plan_hash, training_reward="raw + Phi(next) - Phi(current)",
                      state_version="six_text_scaled_reservations_v2")
        config["dqn"].update(double_dqn=double, target_sync_gradient_steps=250)
        selected = folder / "selected.json"
        if selected.exists() and read(folder / "config.json") == config:
            result = read(selected)
        else:
            print("Training", name, flush=True)
            config_hash = write(folder / "config.json", config)
            # Reuse the archived CUDA loop without editing the original experiment.
            with patch.object(gpu_dqn, "CudaReplay", ShapedReplay):
                result = gpu_dqn.train_gpu(environment(scale), train, val, config, config_hash, folder)
            write(selected, result)
        scores.append(dict(name=name, correct=result["correct"], tokens=result["tokens_charged"]))
    best = min(scores, key=lambda s: (-s["correct"], s["tokens"]))
    folder = source if best["name"] == "original" else OUT / best["name"]
    files = ["config.json", "selected.json", *[f"seed{s}.pt" for s in protocol["seeds"]]]
    write(OUT / "frozen.json", dict(scores=scores, winner=best["name"], plan_sha256=plan_hash,
                                    hashes={f: digest(folder / f) for f in files}))
    print(scores, flush=True)


def test():
    frozen = read(OUT / "frozen.json")
    plan = read(OUT / "plan.json")
    assert digest(OUT / "plan.json") == frozen["plan_sha256"]
    assert digest(Path(__file__)) == plan["script_sha256"]
    assert digest(OUT / "predictor.joblib") == plan["predictor_sha256"]
    assert manifest["splits"] == plan["splits"]
    folder = ORIGINAL / "policies/text_dqn" if frozen["winner"] == "original" else OUT / frozen["winner"]
    assert all(digest(folder / f) == h for f, h in frozen["hashes"].items())
    agents = base.load_agents(folder, protocol, "cpu")
    env = environment(read(folder / "config.json").get("reservation_scale", 1.0))
    predictor = joblib.load(OUT / "predictor.joblib")
    output = dict(frozen_sha256=digest(OUT / "frozen.json"), winner=frozen["winner"])
    for split in ("val", "test"):
        rows = split_rows(split)
        rows = with_predictions(rows, predict_from_model(predictor, [r.question for r in rows]))
        traces = {}
        for seed, agent in zip(protocol["seeds"], agents, strict=True):
            metrics, trace = env.replay(rows, base.make_dqn_policy(agent), seed=seed)
            if split == "val":
                record = read(folder / "selected.json")["seeds"][seed]
                assert metrics["correct"] == record["correct"]
                assert metrics["tokens_charged"] == record["tokens_charged"]
            for start in range(0, len(rows), env.episode_length):
                balance = env.budget
                for event, row in zip(trace[start:start+50], rows[start:start+50], strict=True):
                    action = event["action"]
                    assert event["id"] == row.question["id"]
                    assert action == env.skip or row.upper_costs[action] <= balance
                    assert event["reward"] == (0 if action == env.skip else row.rewards[action])
                    balance -= 0 if action == env.skip else row.fees[action]
                    assert event[env.balance_key] == balance >= 0
            traces[str(seed)] = trace
        write(OUT / f"{split}_traces.json", traces)
        windows = [(split, 0, len(rows))]
        if split == "test":
            windows += [("test_historical", 0, 500), ("test_new", 500, 1000)]
        for key, start, end in windows:
            prior = read(ORIGINAL / ("validation" if key == "val" else key) / "summary.json")
            assert prior["data_sha256"] == manifest["splits"][split]["sha256"]
            methods = prior["methods"]
            methods["tuned_text"] = summarize(traces, env, "优化文本 DQN", start, end)
            ranking = sorted(methods, key=lambda k: (-methods[k]["correct"], methods[k]["cost"], k))
            output[key] = dict(methods=methods, ranking=ranking)
            print(key, ranking.index("tuned_text") + 1, methods["tuned_text"])
    write(OUT / "results.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "test"))
    torch.set_num_threads(1)
    if parser.parse_args().phase == "fit":
        fit()
    else:
        test()
