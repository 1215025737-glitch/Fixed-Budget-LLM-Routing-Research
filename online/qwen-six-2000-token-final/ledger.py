"""Summarize the three seeds and reconcile the token ledger."""

from statistics import mean

def with_evaluation_metrics(metrics, trace, env, validation_length, oracle_correct):
    per_episode = [sum(r["tokens_charged"] for r in trace[start:start+env.episode_length])
                   for start in range(0, len(trace), env.episode_length)]
    if len(trace) != validation_length or any(n > env.budget or n < 0 for n in per_episode):
        raise ValueError("Validation trace does not satisfy the budget protocol.")
    if any(r["remaining_tokens"] < 0 for r in trace) or sum(per_episode) != metrics["tokens_charged"]:
        raise ValueError("Validation token ledger does not reconcile.")
    observed = {(r["id"], r["action"]) for r in trace if r["action"] != env.skip}
    cap = len(per_episode)*env.budget
    gap = oracle_correct-metrics["correct"]
    if gap < 0:
        raise ValueError("A feasible policy exceeded the computed Oracle optimum.")
    return dict(metrics, budget_utilization=metrics["tokens_charged"]/cap,
                unused_tokens=cap-metrics["tokens_charged"], oracle_gap=gap,
                observed_pairs=len(observed), coverage=len(observed)/(validation_length*env.skip),
                per_episode_tokens=per_episode)

def summarize(replays, env, frozen, count, oracle_correct):
    fields = (*env.metric_keys, "budget_utilization", "unused_tokens", "oracle_gap", "observed_pairs", "coverage")
    results, traces = {}, {}
    for name, (runs, deterministic) in replays.items():
        by_seed = []
        traces[name] = {}
        for seed, (metrics, trace) in zip(frozen["seeds"], runs, strict=True):
            by_seed.append(dict(seed=seed, **with_evaluation_metrics(metrics, trace, env, count, oracle_correct)))
            traces[name][str(seed)] = trace
        results[name] = {**{field: mean(row[field] for row in by_seed) for field in fields},
                         "deterministic": deterministic, "seeds": by_seed}
    return results, traces

def text_token_policy(reference, penalty):
    def choose(obs, info, _rng):
        def rank(action):
            fee = info["upper_costs"][action]
            return obs[3 + action] - penalty*fee/reference, -fee, -action

        return max(info["affordable"], key=rank, default=info["skip"])
    return choose
