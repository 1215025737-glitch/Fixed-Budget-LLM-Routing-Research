"""Disjoint LinUCB with a current-information token pacing penalty."""

from dataclasses import dataclass
import json
from math import isfinite
import random
from statistics import mean

import numpy as np


CONTEXT_DIM = 4
CANDIDATES = tuple((alpha, pacing) for alpha in (0.25, 0.75) for pacing in (0.0, 0.15))


def context(obs):
    """Return the intercept and the first three already-normalized DQN features."""
    remaining_budget, requests_left, question_length = obs[:3]
    return np.asarray((1.0, remaining_budget, requests_left, question_length), dtype=np.float64)


def pacing_penalty(obs, info, reference, coefficient):
    # obs[0] / obs[1] is the available budget per remaining request, in units of
    # the frozen per-request reference. Only the current request cost is used.
    pressure = max(0.0, 1.0 - obs[0] / obs[1]) if obs[1] > 0 else 0.0
    return coefficient * pressure * np.asarray(info["upper_costs"], dtype=np.float64) / reference


def choose_action(scores, info):
    skip = info["skip"]
    legal = (j for j, allowed in enumerate(info["action_mask"][:skip]) if allowed)
    costs = info["upper_costs"]
    action = max(legal, key=lambda j: (scores[j], -costs[j], -j), default=skip)
    return action if action != skip and scores[action] > 0 else skip


@dataclass(frozen=True)
class Decision:
    action: int
    expected_reward: float
    raw_ucb: float
    exploratory: bool


class FrozenLinUCB:
    """Greedy checkpoint with immutable fitted coefficients."""

    def __init__(self, theta, reference, pacing):
        self.theta = np.array(theta, dtype=np.float64, copy=True)
        self.theta.setflags(write=False)
        self.reference = reference
        self.pacing = pacing

    def __call__(self, obs, info, _rng):
        estimates = np.clip(self.theta @ context(obs), 0.0, 1.0)
        return choose_action(estimates - pacing_penalty(obs, info, self.reference, self.pacing), info)


class BudgetedLinUCB:
    """Learn a distinct ridge model for each arm from observed feedback."""

    def __init__(self, model_count, reference, *, alpha, pacing, regularization=1.0):
        if model_count <= 0 or not all(isfinite(v) for v in (reference, alpha, pacing, regularization)):
            raise ValueError("Invalid LinUCB model count or parameters.")
        if reference <= 0 or regularization <= 0 or alpha < 0 or pacing < 0:
            raise ValueError("Reference and regularization must be positive and penalties nonnegative.")
        self.model_count = model_count
        self.reference = reference
        self.alpha = alpha
        self.pacing = pacing
        eye = np.repeat(np.eye(CONTEXT_DIM)[None, :, :], model_count, axis=0)
        self.A = regularization * eye
        self.inverse = eye / regularization
        self.b = np.zeros((model_count, CONTEXT_DIM))
        self.theta = np.zeros_like(self.b)
        self.observed_pairs = set()

    def decide(self, obs, info):
        x = context(obs)
        expected = self.theta @ x
        clipped = np.clip(expected, 0.0, 1.0)
        variance = self.inverse @ x @ x
        bonus = self.alpha * np.sqrt(np.maximum(variance, 0.0))
        raw_ucb = expected + bonus
        penalty = pacing_penalty(obs, info, self.reference, self.pacing)
        greedy = choose_action(clipped - penalty, info)
        action = choose_action(clipped + bonus - penalty, info)
        if action == self.model_count:
            return Decision(action, 0.0, 0.0, action != greedy)
        return Decision(action, float(clipped[action]), float(raw_ucb[action]), action != greedy)

    def update(self, question_id, obs, action, reward):
        """Consume one selected reward and return whether it was a new observation."""
        if not 0 <= action <= self.model_count or reward not in (0, 1):
            raise ValueError("Invalid action or binary reward.")
        pair = (question_id, action)
        if action == self.model_count or pair in self.observed_pairs:
            return False
        x = context(obs)
        projected = self.inverse[action] @ x
        self.inverse[action] -= np.outer(projected, projected) / (1 + x @ projected)
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x
        self.theta[action] = self.inverse[action] @ self.b[action]
        self.observed_pairs.add(pair)
        return True

    def freeze(self):
        return FrozenLinUCB(self.theta, self.reference, self.pacing)


def train_seed(env, train, val, settings, episodes, validate_every, seed):
    rng = random.Random(seed)
    bandit = BudgetedLinUCB(env.skip, env.reference, **settings)
    pair_space = len(train) * env.skip
    history = []
    validation = []
    unique_by_action = [0] * env.skip
    best = None
    best_policy = None
    for episode in range(1, episodes + 1):
        rows = rng.sample(train, env.episode_length)
        replay = env.episode(rows)
        action_counts = [0] * env.action_dim
        exploration_choices = [0] * env.skip
        novel = explored = predictions = 0
        error = ucb_sum = 0.0
        for row in rows:
            obs, info = replay.observe()
            decision = bandit.decide(obs, info)
            action = decision.action
            reward = replay.step(action)
            action_counts[action] += 1
            explored += decision.exploratory
            if action != env.skip:
                exploration_choices[action] += decision.exploratory
                predictions += 1
                error += abs(decision.expected_reward - reward)
                ucb_sum += decision.raw_ucb
                new_observation = bandit.update(row.question["id"], obs, action, reward)
                novel += new_observation
                unique_by_action[action] += new_observation
        unique = len(bandit.observed_pairs)
        history.append(dict(
            episode=episode, episode_reward=replay.correct, prediction_mae=error/predictions if predictions else None,
            raw_ucb_mean=ucb_sum/predictions if predictions else None, exploration_count=explored,
            action_counts=action_counts, exploration_choices=exploration_choices,
            distinct_observed_pairs=unique, new_observations=novel,
            distinct_observations_by_model=unique_by_action.copy(),
            observation_coverage=unique/pair_space,
        ))
        if episode % validate_every == 0:
            policy = bandit.freeze()
            metrics, _ = env.replay(val, policy, seed=seed)
            row = dict(seed=seed, episode=episode, **metrics, distinct_observed_pairs=unique,
                       observation_coverage=unique/pair_space, distinct_observations_by_model=unique_by_action.copy())
            validation.append(row)
            if best is None or _ranking(row, env.spend_key) < _ranking(best, env.spend_key):
                best = row
                best_policy = policy
    return best_policy, best, history, validation


def _ranking(row, spend_key):
    return (-row["correct"], row[spend_key], row["episode"])


def summarize_exploration(report):
    """Aggregate arm choices and unique feedback from selected option's training logs."""
    model_count = len(report["model_order"])
    rows = []
    for metrics in report["seeds"]:
        seed = metrics["seed"]
        history = report["training_by_seed"][str(seed)]
        choice_counts = [sum(row["action_counts"][i] for row in history) for i in range(model_count)]
        by_arm = None
        if "exploration_choices" in history[0]:
            by_arm = [sum(row["exploration_choices"][i] for row in history) for i in range(model_count)]
        rows.append(dict(
            seed=seed, model_choices=choice_counts, exploration_choices=by_arm,
            exploration_events=sum(row["exploration_count"] for row in history),
            unique_observations=history[-1]["distinct_observations_by_model"],
        ))
    return rows


def fit_budgeted_bandits(env, train, val, out, *, episodes=600, validate_every=25, seeds=(0, 1, 2)):
    """Select a shared LinUCB option and one frozen validation checkpoint per seed."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be nonempty and distinct.")
    if validate_every <= 0 or episodes < validate_every or episodes % validate_every:
        raise ValueError("Training must complete at least one full validation interval.")
    if len(train) < env.episode_length or not val or len(val) % env.episode_length:
        raise ValueError("Training and validation need complete replay episodes.")

    chosen = None
    chosen_key = None
    candidate_results = []
    for index, (alpha, pacing) in enumerate(CANDIDATES):
        settings = dict(alpha=alpha, pacing=pacing, regularization=1.0)
        runs = [train_seed(env, train, val, settings, episodes, validate_every, seed) for seed in seeds]
        seed_metrics = [run[1] for run in runs]
        correct = mean(row["correct"] for row in seed_metrics)
        spent = mean(row[env.spend_key] for row in seed_metrics)
        candidate_results.append(dict(candidate=index, **settings, correct=correct,
                                      accuracy=correct/len(val), **{env.spend_key: spent}, seeds=seed_metrics))
        key = (-correct, spent, index)
        if chosen_key is None or key < chosen_key:
            chosen = index, settings, runs
            chosen_key = key

    index, settings, runs = chosen
    policies, metrics, training, validation = zip(*runs, strict=True)
    report = dict(
        selected_candidate_index=index, selected_options=settings, candidate_results=candidate_results,
        budget_per_episode=env.budget, episode_length=env.episode_length, model_order=list(env.models),
        seeds=list(metrics), training_by_seed={str(seed): history for seed, history in zip(seeds, training, strict=True)},
        validation_by_seed={str(seed): history for seed, history in zip(seeds, validation, strict=True)},
    )
    report["exploration_by_seed"] = summarize_exploration(report)
    out.mkdir(parents=True, exist_ok=True)
    (out/"bandit_training.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    weights = [dict(seed=seed, episode=row["episode"], theta=policy.theta.tolist(),
                    reference=policy.reference, pacing=policy.pacing)
               for seed, row, policy in zip(seeds, metrics, policies, strict=True)]
    (out/"bandit_weights.json").write_text(json.dumps(weights, indent=2)+"\n", encoding="utf-8")
    return list(policies), report


def load_budgeted_bandits(out):
    """Restore the saved policies in the same seed order as their validation report."""
    report = json.loads((out/"bandit_training.json").read_bytes())
    if "exploration_by_seed" not in report:
        report["exploration_by_seed"] = summarize_exploration(report)
    weights = json.loads((out/"bandit_weights.json").read_bytes())
    policies = []
    model_count = len(report["model_order"])
    for saved, metrics in zip(weights, report["seeds"], strict=True):
        theta = np.asarray(saved["theta"], dtype=np.float64)
        if (saved["seed"] != metrics["seed"] or saved["episode"] != metrics["episode"]
                or saved["pacing"] != report["selected_options"]["pacing"]
                or theta.shape != (model_count, CONTEXT_DIM) or not np.isfinite(theta).all()):
            raise ValueError("Bandit weights differ from the saved run report.")
        policies.append(FrozenLinUCB(theta, saved["reference"], saved["pacing"]))
    return policies, report
