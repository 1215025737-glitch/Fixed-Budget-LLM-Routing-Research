"""Offline budget replay of a frozen development model pool."""

from dataclasses import dataclass
import hashlib
import json
import random
from statistics import mean

from collect import DEVELOPMENT_RATES, ROOT, cost
from pilot import payload


MODELS = tuple(DEVELOPMENT_RATES)
REFERENCE_MODEL = "deepseek-ai/DeepSeek-V3.2"
SKIP = len(MODELS)
EPISODE_LENGTH = 50
MAX_QUESTION_BYTES = 1800
EXPECTED_COUNTS = {"train": 600, "val": 150}


@dataclass(frozen=True)
class ReplayRow:
    question: dict
    rewards: tuple
    fees: tuple
    upper_costs: tuple
    probabilities: tuple = ()


def read_development(source=ROOT / "artifacts/full_development", models=MODELS):
    manifest = json.loads((source / "summary.json").read_bytes())
    if not manifest["complete"] or tuple(manifest["model_order"]) != tuple(models):
        raise ValueError("The complete export and frozen model order are required.")
    splits = {}
    hashes = {}
    seen_ids = set()
    for split, count in EXPECTED_COUNTS.items():
        raw = (source / f"{split}.jsonl").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != manifest["splits"][split]["export_sha256"]:
            raise ValueError(f"Export checksum differs for {split}.")
        records = [json.loads(line) for line in raw.splitlines()]
        if len(records) != count:
            raise ValueError(f"Unexpected number of records in {split}.")
        for record in records:
            if record["id"] in seen_ids or set(record["responses"]) != set(models):
                raise ValueError(f"Invalid question ID or incomplete model pool in {split}.")
            if len(record["question"].encode("utf-8")) > MAX_QUESTION_BYTES:
                raise ValueError(f"Question exceeds the frozen byte limit: {record['id']}.")
            seen_ids.add(record["id"])
        splits[split] = records
        hashes[split] = digest
    return splits, hashes


def choose_output_reservations(training_records, models=MODELS):
    caps = []
    for model in models:
        observed_max = max(
            (record["responses"][model]["usage"]["completion_tokens"]
             for record in training_records if record["responses"][model]["usage"] is not None),
            default=0,
        )
        caps.append(48 if observed_max <= 48 else 1 << (observed_max - 1).bit_length())
    return tuple(caps)


def input_token_bound(question, model):
    return sum(len(message["content"].encode("utf-8"))
               for message in payload(question, model)["messages"]) + 128


def reservations(question, output_caps, models=MODELS):
    return tuple(
        cost(model, input_token_bound(question, model), max_output)
        for model, max_output in zip(models, output_caps, strict=True)
    )


def make_rows(records, output_caps, models=MODELS):
    for record in records:
        question = {key: record[key] for key in ("id", "question", "options")}
        upper_costs = reservations(question, output_caps, models)
        rewards = []
        fees = []
        for model, upper in zip(models, upper_costs, strict=True):
            attempt = record["responses"][model]
            estimate = attempt["estimated_micro_cny"]
            reward = attempt["correct"]
            fee = upper if estimate is None else estimate
            if reward not in (0, 1) or not 0 <= fee <= upper:
                raise ValueError(f"Missing score or fee exceeds reservation: {record['id']} / {model}.")
            rewards.append(reward)
            fees.append(fee)
        yield ReplayRow(question, tuple(rewards), tuple(fees), upper_costs)


def episode_budget(training_rows):
    model_index = MODELS.index(REFERENCE_MODEL)
    reference = mean(row.fees[model_index] for row in training_rows)
    return reference, round(0.5 * EPISODE_LENGTH * reference)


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
