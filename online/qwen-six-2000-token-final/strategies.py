"""Fixed-model, random, greedy, and mixture routing baselines."""

def fixed_policy(model_index):
    def act(_obs, info, _rng):
        return model_index if model_index in info["affordable"] else info["skip"]

    return act

def uniform_affordable(_obs, info, rng):
    affordable = info["affordable"]
    return rng.choice(affordable) if affordable else info["skip"]

def reserve_random(_obs, info, rng):
    candidates = info["feasible"] or info["affordable"]
    return rng.choice(candidates) if candidates else info["skip"]

def reserve_mean_policy(means):
    def act(_obs, info, _rng):
        candidates = info["feasible"] or info["affordable"]
        upper_costs = info["upper_costs"]
        return min(
            candidates,
            key=lambda index: (-means[index], upper_costs[index], index),
            default=info["skip"],
        )

    return act

def static_mixture_policy(weights):
    def act(_obs, info, rng):
        candidates = info["feasible"] or info["affordable"]
        if not candidates:
            return info["skip"]
        active_weights = [weights[index] for index in candidates]
        if sum(active_weights) == 0:
            return rng.choice(candidates)
        return rng.choices(candidates, weights=active_weights, k=1)[0]

    return act
