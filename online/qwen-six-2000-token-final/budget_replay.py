"""Fixed token-budget replay."""

from dataclasses import dataclass
import random

from archived_request import payload
from protocol import EPISODE_LENGTH, MODELS, cost

MAX_QUESTION_BYTES = 1800

@dataclass(frozen=True)
class ReplayRow:
    question: dict
    rewards: tuple
    fees: tuple
    upper_costs: tuple
    probabilities: tuple = ()

def input_token_bound(question, model):
    return sum(len(message["content"].encode("utf-8"))
               for message in payload(question, model)["messages"]) + 128

def reservations(question, output_caps, models=MODELS):
    return tuple(
        cost(model, input_token_bound(question, model), max_output)
        for model, max_output in zip(models, output_caps, strict=True)
    )

def results(correct, served, cost_micro, total):
    return dict(correct=correct, served=served, cost_micro=cost_micro, cost_cny=cost_micro/1e6,
                accuracy=correct/total)

class BudgetReplay:
    spend_key = "cost_micro"
    balance_key = "remaining_micro"
    metric_keys = ("accuracy", "correct", "served", "cost_micro", "cost_cny")

    def __init__(self, budget, reference, output_caps, models=MODELS):
        self.models = tuple(models)
        if not self.models or len(set(self.models)) != len(self.models):
            raise ValueError("The replay requires a nonempty pool of distinct models.")
        self.skip = len(self.models)
        self.action_dim = self.skip + 1
        self.state_dim = 3 + 2 * self.skip
        self.episode_length = EPISODE_LENGTH
        self.budget = budget
        self.reference = reference
        longest_question = {"question": "x"*MAX_QUESTION_BYTES, "options": 10}
        self.reserve_per_future_request = min(self.reserve(longest_question, output_caps))

    def reserve(self, question, output_caps):
        return reservations(question, output_caps, self.models)

    def episode(self, rows):
        if len(rows) != self.episode_length:
            raise ValueError("Each replay episode requires the frozen 50-request length.")
        return ReplayEpisode(self, rows)

    def measure(self, correct, served, spent, total):
        return results(correct, served, spent, total)

    def replay(self, rows, policy, seed=0):
        correct = served = spent = 0
        trace = []
        for start in range(0, len(rows), self.episode_length):
            ep = self.episode(rows[start:start+self.episode_length])
            episode_index = start // self.episode_length
            rng = random.Random(seed * 1000003 + episode_index)
            while not ep.done:
                obs, info = ep.observe()
                qid = ep.rows[ep.index].question["id"]
                action = policy(obs, info, rng)
                reward = ep.step(action)
                trace.append({"id": qid, "episode": episode_index, "action": action, "reward": reward,
                              self.spend_key: ep.last_fee, self.balance_key: ep.remaining})
            correct += ep.correct
            served += ep.served
            spent += self.budget - ep.remaining
        return self.measure(correct, served, spent, len(rows)), trace

class ReplayEpisode:
    def __init__(self, environment, rows):
        self.env = environment
        self.rows = rows
        self.remaining = environment.budget
        self.index = 0
        self.correct = 0
        self.served = 0
        self.last_fee = 0

    @property
    def done(self):
        return self.index == len(self.rows)

    def observe(self):
        if self.done:
            return (0.0,)*self.env.state_dim, {"action_mask": (False,)*self.env.skip+(True,)}
        row = self.rows[self.index]
        left = len(self.rows) - self.index
        mask = tuple(fee <= self.remaining for fee in row.upper_costs)
        affordable = tuple(i for i, legal in enumerate(mask) if legal)
        floor = (left - 1) * self.env.reserve_per_future_request
        feasible = tuple(i for i in affordable if self.remaining - row.upper_costs[i] >= floor)
        obs = (
            self.remaining/(self.env.episode_length*self.env.reference),
            left/self.env.episode_length,
            len(row.question["question"].encode("utf-8"))/MAX_QUESTION_BYTES,
            *row.probabilities,
            *(fee/self.env.reference for fee in row.upper_costs),
        )
        return obs, dict(action_mask=mask+(True,), affordable=affordable, feasible=feasible,
                         upper_costs=row.upper_costs, skip=self.env.skip, row_index=self.index)

    def step(self, action):
        if self.done:
            raise RuntimeError("The episode has ended.")
        row = self.rows[self.index]
        skip = self.env.skip
        if not 0 <= action <= skip or (action < skip and row.upper_costs[action] > self.remaining):
            raise ValueError(f"Illegal action {action} at request {row.question['id']}.")
        reward = 0
        self.last_fee = 0
        if action != skip:
            reward = row.rewards[action]
            self.last_fee = row.fees[action]
            self.correct += reward
            self.remaining -= self.last_fee
            self.served += 1
        self.index += 1
        return reward

    def metrics(self):
        return self.env.measure(self.correct, self.served, self.env.budget-self.remaining, len(self.rows))

def token_reservations(question, output_caps, models=MODELS):
    return tuple(input_token_bound(question, model) + cap
                 for model, cap in zip(models, output_caps, strict=True))

@dataclass(frozen=True)
class TokenReplayRow(ReplayRow):
    reported: tuple = ()
    money_micro: tuple = ()

def make_token_rows(records, output_caps, models=MODELS):
    for record in records:
        question = {key: record[key] for key in ("id", "question", "options")}
        limits = token_reservations(question, output_caps, models)
        rewards, fees, reported, money = [], [], [], []
        for model, reserve in zip(models, limits, strict=True):
            attempt = record["responses"][model]
            usage = attempt["usage"]
            tokens = None if usage is None else usage["total_tokens"]
            charge = reserve if tokens is None else tokens
            reward = attempt["correct"]
            if (type(charge) is not int or not 0 < charge <= reserve or reward not in (0, 1)
                    or (tokens is not None and tokens != usage["prompt_tokens"]+usage["completion_tokens"])):
                raise ValueError(f"Invalid token usage or reward: {record['id']} / {model}")
            rewards.append(reward)
            fees.append(charge)
            reported.append(tokens)
            money.append(attempt["estimated_micro_cny"])
        yield TokenReplayRow(question, tuple(rewards), tuple(fees), limits,
                             reported=tuple(reported), money_micro=tuple(money))

class TokenBudgetReplay(BudgetReplay):
    spend_key = "tokens_charged"
    balance_key = "remaining_tokens"
    metric_keys = ("accuracy", "correct", "served", "tokens_charged", "reported_tokens",
                   "held_tokens", "observed_cost_cny")

    def reserve(self, question, output_caps):
        return token_reservations(question, output_caps, self.models)

    def measure(self, correct, served, spent, total):
        return dict(correct=correct, served=served, tokens_charged=spent, accuracy=correct/total)

    def replay(self, rows, policy, seed=0):
        metrics, trace = super().replay(rows, policy, seed=seed)
        observed = held = money = 0
        for row, event in zip(rows, trace, strict=True):
            action = event["action"]
            if action == self.skip:
                continue
            tokens = row.reported[action]
            if tokens is None:
                held += event["tokens_charged"]
            else:
                observed += tokens
                money += row.money_micro[action]
        if observed + held != metrics["tokens_charged"]:
            raise ValueError("Token ledger failed to reconcile.")
        return dict(**metrics, reported_tokens=observed, held_tokens=held,
                    observed_cost_cny=money/1e6), trace
