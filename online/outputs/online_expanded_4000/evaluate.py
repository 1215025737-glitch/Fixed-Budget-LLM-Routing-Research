"""Validate policies and replay the expanded data in its archived episode order."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev
import sys

from train import PROJECTS, ROOT, RUN, digest, load, read, replay_rows, use_project, write


NAMES = {
    "dqn_text": "文本 DQN", "dqn_feedback": "仅反馈 DQN", "dqn_3_features": "三维 DQN",
    "reserve_text_dqn": "预算预留文本 DQN", "text_rule_guided_dqn": "文本预算规则＋DQN",
    "length_reserve_guided_dqn": "长度预算规则＋DQN", "length_reserve_rule": "长度预算规则",
    "text_token_rule": "文本预测＋成本规则", "budgeted_linucb": "Budgeted LinUCB",
    "reserve_mean_greedy": "预算感知平均得分贪心", "static_mixture": "静态混合",
    "reserve_random": "预算预留随机", "uniform_affordable": "可支付模型均匀随机",
}


def mixtures(n):
    for i in range(n):
        yield [int(k == i) for k in range(n)]
    for i, j in combinations(range(n), 2):
        for weight in (0.25, 0.50, 0.75):
            yield [weight if k == i else 1 - weight if k == j else 0 for k in range(n)]
    yield [1/n] * n


def metrics(trace, env):
    return {
        "correct": sum(step["reward"] for step in trace),
        "covered": sum(step["action"] != env.skip for step in trace),
        "cost": sum(step[env.spend_key] for step in trace),
    }


def summarize(runs, env, label, start, stop):
    seeds = [dict(seed=seed, **metrics(trace[start:stop], env)) for seed, trace in runs.items()]
    n = stop - start
    return dict(label=label, correct=mean(v["correct"] for v in seeds),
                accuracy=mean(v["correct"] for v in seeds) / n,
                correct_sd=stdev(v["correct"] for v in seeds) if len(seeds) > 1 else None,
                coverage=mean(v["covered"] for v in seeds) / n,
                cost=mean(v["cost"] for v in seeds), seeds=seeds)


def build(group):
    import joblib
    import torch

    torch.set_num_threads(1)
    project, base, protocol, manifest = use_project(group)
    from budgeted_bandit import load_budgeted_bandits
    from oracle_dp import evaluate_oracle
    from predictors import predict_from_model, with_predictions
    from strategies import fixed_policy, reserve_mean_policy, reserve_random, static_mixture_policy, uniform_affordable
    sys.path.append(str(ROOT / "outputs/在线实验_完整排名"))
    from compare import PENALTIES, WEIGHTS, audit_events, fit_length, guided, make_basic_policy, with_length

    tokens = group == "six_token"
    out = RUN / group
    prior = read(ROOT / "outputs/在线实验_完整排名" / group / "frozen.json")
    trained = read(out / "trained.json")
    dev_hashes = {s: manifest["splits"][s]["sha256"] for s in ("train", "val")}
    if trained["dataset_sha256"] != dev_hashes or trained["source_protocol_sha256"] != digest(project / "protocol.json"):
        raise ValueError("Checkpoints are not from this development split and protocol")
    policy_dir = out / "policies"
    env = base.environment(protocol)
    guided_env = base.environment(protocol)
    seeds = tuple(protocol["seeds"])
    raw_train, raw_val = (load(group, manifest, split) for split in ("train", "val"))
    train, val = (replay_rows(group, raw, protocol, base) for raw in (raw_train, raw_val))
    predictor = joblib.load(policy_dir / "text_dqn/predictor.joblib")
    agents = {name: base.load_agents(policy_dir / name, protocol, "cpu") for name in
              ("text_dqn", "feedback_dqn", "three_feature_dqn")}
    bandits, _ = load_budgeted_bandits(policy_dir / "linucb")
    length = fit_length(train)
    long_path = policy_dir / "length_predictor.joblib"
    joblib.dump(length, long_path)
    train_means = tuple(mean(r.rewards[i] for r in train) for i in range(env.skip))
    guided_env.reserve_per_future_request = min(mean(r.fees[i] for r in train) for i in range(env.skip))
    text_penalty = prior["text_penalty"]

    def state_views(raw, rows):
        feedback = with_predictions(rows, [(0.0,) * env.skip] * len(rows))
        if tokens:
            text = with_predictions(rows, predict_from_model(predictor, [r.question for r in rows]))
        else:
            from tuning_features import transform
            text = transform(read(policy_dir / "text_dqn/config.json")["features"],
                             rows, raw, predictor, env.reference)
        return feedback, text, with_length(text, length)

    def simulate(e, rows, policies, verify=False, deterministic=False):
        cases = [(seeds[0], policies[0])] if deterministic else zip(seeds, policies, strict=True)
        values = {}
        for seed, policy in cases:
            performance, trace = e.replay(rows, policy, seed=seed)
            if verify:
                audit_events(rows, e, performance, trace)
            values[str(seed)] = trace
        return values

    def mean_validation(e, rows, policies, deterministic=False):
        traces = simulate(e, rows, policies, deterministic=deterministic)
        result = [metrics(trace, e) for trace in traces.values()]
        return dict(correct=mean(r["correct"] for r in result), cost=mean(r["cost"] for r in result))

    def selected(candidates):
        return min(candidates, key=lambda row: (-row["correct"], row["cost"], row["index"]))

    _, val_text, val_combined = state_views(raw_val, val)
    features = len(val_text[0].probabilities)
    mixture_scores = [
        dict(index=i, weights=weight, **mean_validation(env, val, [static_mixture_policy(weight)] * len(seeds)))
        for i, weight in enumerate(mixtures(env.skip))
    ]
    weights = selected(mixture_scores)["weights"]
    length_scores = [
        dict(index=i, value=p, **mean_validation(guided_env, val_combined,
                                                [guided(guided_env, features, "length", p)], True))
        for i, p in enumerate(PENALTIES)
    ]
    length_penalty = selected(length_scores)["value"]

    def guided_weights(kind, penalty):
        return [
            dict(index=i, value=weight, **mean_validation(
                guided_env, val_combined,
                [guided(guided_env, features, kind, penalty, weight, agent) for agent in agents["text_dqn"]]))
            for i, weight in enumerate(WEIGHTS)
        ]

    length_q_scores = guided_weights("length", length_penalty)
    text_q_scores = guided_weights("text", text_penalty)
    length_weight = selected(length_q_scores)["value"]
    text_weight = selected(text_q_scores)["value"]
    candidates = dict(static_mixture=mixture_scores, length_penalty=length_scores,
                      length_q_weight=length_q_scores, text_q_weight=text_q_scores)
    candidate_sha = write(out / "validation_candidates.json", candidates)
    frozen = dict(
        group=group, development_sha256=dev_hashes, test_sha256=manifest["splits"]["test"]["sha256"],
        script_sha256=digest(Path(__file__)), candidates_sha256=candidate_sha,
        seeds=seeds, train_means=train_means, static_mixture_weights=weights,
        length_penalty=length_penalty, length_q_weight=length_weight, text_penalty=text_penalty,
        text_q_weight=text_weight, trained_future_reserve=guided_env.reserve_per_future_request,
        base_future_reserve=env.reserve_per_future_request,
        policy_sha256={p.relative_to(policy_dir).as_posix(): digest(p) for p in sorted(policy_dir.rglob("*"))
                       if p.is_file() and p.name in {
                           "config.json", "selected.json", "predictor.joblib", "length_predictor.joblib",
                           "bandit_weights.json", "seed0.pt", "seed1.pt", "seed2.pt",
                       }},
    )
    freeze_sha = write(out / "frozen.json", frozen)
    print(f"{group} frozen on validation: {freeze_sha}", flush=True)

    def policies(raw, rows):
        feedback, text, combined = state_views(raw, rows)
        def shared(policy, views=feedback, deterministic=True, e=env):
            return e, views, [policy] if deterministic else [policy] * len(seeds), deterministic

        def tri(learned, views, e=env):
            return e, views, learned, False

        make_dqn = base.make_dqn_policy if tokens else base.dqn_policy
        mapping = {f"fixed_{i}": shared(fixed_policy(i)) for i in range(env.skip)}
        mapping.update(
            uniform_affordable=shared(uniform_affordable, deterministic=False),
            reserve_random=shared(reserve_random, deterministic=False),
            static_mixture=shared(static_mixture_policy(weights), deterministic=False),
            reserve_mean_greedy=shared(reserve_mean_policy(train_means)),
            budgeted_linucb=tri(bandits, feedback),
            dqn_text=tri([make_dqn(a) for a in agents["text_dqn"]], text),
            dqn_feedback=tri([make_dqn(a) for a in agents["feedback_dqn"]], feedback),
            dqn_3_features=tri([make_basic_policy(a) for a in agents["three_feature_dqn"]], rows),
            text_token_rule=shared(guided(guided_env, features, "text", text_penalty), combined, e=guided_env),
            length_reserve_rule=shared(guided(guided_env, features, "length", length_penalty), combined, e=guided_env),
            length_reserve_guided_dqn=tri([
                guided(guided_env, features, "length", length_penalty, length_weight, a)
                for a in agents["text_dqn"]], combined, guided_env),
            text_rule_guided_dqn=tri([
                guided(guided_env, features, "text", text_penalty, text_weight, a)
                for a in agents["text_dqn"]], combined, guided_env),
            reserve_text_dqn=tri([
                guided(guided_env, features, "reserve_q", agent=a) for a in agents["text_dqn"]], combined, guided_env),
        )
        return mapping

    development_ids = {r["id"] for r in (*raw_train, *raw_val)}
    for name, source in (("validation", "val"), ("test", "test")):
        raw = raw_val if name == "validation" else load(group, manifest, source)
        if name == "test" and development_ids & {r["id"] for r in raw}:
            raise ValueError("Test questions overlap development questions")
        rows = replay_rows(group, raw, protocol, base)
        traces = {method: simulate(e, observations, actions, verify=True, deterministic=deterministic)
                  for method, (e, observations, actions, deterministic) in policies(raw, rows).items()}
        actual_oracle, oracle_trace = evaluate_oracle(env, rows)
        audit_events(rows, env, actual_oracle, oracle_trace)
        write(out / name / "evaluation_traces.json", {"methods": traces, "oracle_dp": oracle_trace})
        slices = {name: (0, len(rows))}
        if name == "test":
            old = manifest["splits"]["test"]["original_prefix"]
            slices.update(test_historical=(0, old), test_new=(old, len(rows)))
        for split, (start, stop) in slices.items():
            methods = {method: summarize(value, env, label_for(method, env.models), start, stop)
                       for method, value in traces.items()}
            oracle = metrics(oracle_trace[start:stop], env)
            if any(m["correct"] > oracle["correct"] for m in methods.values()):
                raise RuntimeError("A routable policy exceeded Oracle DP")
            ranking = sorted(methods, key=lambda method: (-methods[method]["correct"], methods[method]["cost"], method))
            summary = dict(questions=stop-start, methods=methods, ranking=ranking, oracle_dp=oracle,
                           data_sha256=manifest["splits"][source]["sha256"], freeze_sha256=freeze_sha,
                           budget_per_episode=env.budget, unit=manifest["unit"], episode_length=50,
                           episode_offset=start//50)
            write(out / split / "summary.json", summary)
            save_rank(out / split / "ranking.csv", summary)
            print(f"{group} {split}: {ranking[0]} {methods[ranking[0]]['correct']:.2f}/{stop-start}; "
                  f"Oracle {oracle['correct']}", flush=True)


def label_for(name, models):
    return "固定 " + models[int(name[6:])] if name.startswith("fixed_") else NAMES[name]


def save_rank(path, summary):
    fields = ("rank", "method", "label", "correct", "accuracy", "correct_sd", "coverage", "cost")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, method in enumerate(summary["ranking"], 1):
            row = summary["methods"][method]
            writer.writerow({"rank": i, "method": method, **{k: row[k] for k in fields[2:]}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=PROJECTS)
    build(parser.parse_args().group)


if __name__ == "__main__":
    main()
