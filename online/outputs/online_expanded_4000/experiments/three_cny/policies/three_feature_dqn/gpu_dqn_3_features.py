"""Train independent masked DQN seeds with CUDA-resident rollouts and replay."""

import json
import random
from statistics import mean
from time import perf_counter

import torch
from torch import nn

from dqn_agent import DQNAgent
from protocol import SEEDS
from budget_replay import MAX_QUESTION_BYTES


def greedy_action(agent, observation, mask):
    if agent.settings.get("answer_if_affordable") and any(mask[:-1]):
        mask = (*mask[:-1], False)
    return agent.act(observation, mask, epsilon=0)


class CudaReplay:
    """One CUDA graph per step type, with one network and replay ring per seed."""

    def __init__(self, env, rows, agents, config):
        self.env = env
        self.settings = config["dqn"]
        self.n_seeds = len(agents)
        self.n_rows = len(rows)
        self.device = agents[0].device
        self.length = env.episode_length
        self.state_dim = env.state_dim
        self.action_dim = env.action_dim
        self.skip = env.skip
        lines = self.settings.get("budget_potential")
        if lines:
            self.potential_lines = self.tensor(lines, torch.float32)
        else:
            self.potential_lines = None
        self.capacity = self.settings["replay_capacity"]
        self.batch_size = self.settings["batch_size"]
        self.seed_index = torch.arange(self.n_seeds, device=self.device)

        self.parameter_names = tuple(dict(agents[0].online.named_parameters()))
        weights = [dict(agent.online.named_parameters()) for agent in agents]
        self.online = nn.ParameterList([
            nn.Parameter(torch.stack([state[name].detach() for state in weights]))
            for name in self.parameter_names
        ])
        self.target = [param.detach().clone() for param in self.online]
        self.optimizer = torch.optim.Adam(self.online, lr=self.settings["learning_rate"],
                                          fused=True, capturable=True)

        self.costs = self.tensor([(*row.fees, 0) for row in rows], torch.long)
        self.rewards = self.tensor([(*row.rewards, 0) for row in rows], torch.float32)
        self.reservations = self.tensor([(*row.upper_costs, 0) for row in rows], torch.long)
        self.context = self.tensor([
            (len(row.question["question"].encode("utf-8")) / MAX_QUESTION_BYTES,
             *row.probabilities, *(fee / env.reference for fee in row.upper_costs))
            for row in rows
        ], torch.float32)
        self.context = self.context[:, :1].contiguous()
        if self.context.shape[1] + 2 != self.state_dim:
            raise ValueError("Training observations do not match the configured state dimension.")
        self.remaining_fraction = self.tensor(
            [remaining / self.length for remaining in range(self.length, 0, -1)], torch.float32
        )
        self.questions = self.zeros((self.n_seeds, self.length), torch.long)
        self.exploration = self.zeros((self.n_seeds, self.length, 2), torch.float32)
        self.batch_indices = self.zeros((self.n_seeds, self.length, self.batch_size), torch.long)
        self.position = self.zeros((1,), torch.long)
        self.steps = self.zeros((1,), torch.long)
        self.remaining = self.zeros((self.n_seeds,), torch.long)
        self.loss_total = self.zeros((self.n_seeds,), torch.float32)
        self.episode_reward = self.zeros((self.n_seeds,), torch.float32)
        self.observed = self.zeros((self.n_seeds, self.n_rows, self.action_dim), torch.bool)
        self.observed_true = torch.ones(self.n_seeds, dtype=torch.bool, device=self.device)
        self.terminal_mask = torch.arange(self.action_dim, device=self.device).eq(self.skip)

        self.obs = self.zeros((self.n_seeds, self.capacity, self.state_dim), torch.float32)
        self.actions = self.zeros((self.n_seeds, self.capacity), torch.long)
        self.reward = self.zeros((self.n_seeds, self.capacity), torch.float32)
        self.next_obs = torch.zeros_like(self.obs)
        self.next_mask = self.terminal_mask.expand(self.n_seeds, self.capacity, -1).clone()
        self.done = self.zeros((self.n_seeds, self.capacity), torch.bool)
        self.rollout_graph, self.update_graph = self.capture()

    def tensor(self, values, dtype):
        return torch.tensor(values, dtype=dtype, device=self.device)

    def zeros(self, shape, dtype):
        return torch.zeros(shape, dtype=dtype, device=self.device)

    @staticmethod
    def forward(params, value):
        for index in range(0, len(params), 2):
            weight, bias = params[index:index+2]
            value = torch.baddbmm(bias[:, None], value, weight.transpose(1, 2))
            if index + 2 < len(params):
                value = nn.functional.relu(value)
        return value

    def features(self, row, position):
        remaining = (self.remaining.to(torch.float64) / (self.length * self.env.reference)).float()
        steps = self.remaining_fraction.index_select(0, position).expand(self.n_seeds)
        obs = torch.cat((remaining[:, None], steps[:, None], self.context[row]), dim=1)
        legal = self.reservations[row] <= self.remaining[:, None]
        if self.settings.get("answer_if_affordable"):
            affordable = legal[:, :self.skip]
            legal = torch.cat((affordable, ~affordable.any(dim=1, keepdim=True)), dim=1)
        return obs, legal

    def budget_value(self, obs):
        return self.length * (obs[:, :2] @ self.potential_lines.T).amin(dim=1)

    @torch.no_grad()
    def rollout(self):
        row = self.questions.index_select(1, self.position).squeeze(1)
        obs, legal = self.features(row, self.position)
        q = self.forward(self.online, obs[:, None]).squeeze(1)
        greedy = q.masked_fill(~legal, -torch.inf).argmax(1)

        progress = (self.steps.float() / self.settings["epsilon_decay_env_steps"]).clamp(max=1.0)
        epsilon = self.settings["epsilon_start"] * (1.0 - progress) + self.settings["epsilon_end"] * progress
        draws = self.exploration.index_select(1, self.position).squeeze(1)
        rank = torch.minimum((draws[:, 1] * legal.sum(1)).long(), legal.sum(1)-1)
        random_action = (legal & legal.cumsum(1).eq(rank[:, None]+1)).long().argmax(1)
        action = torch.where(draws[:, 0] < epsilon, random_action, greedy)

        # Fetch recorded reward and actual token use only for the selected action.
        cost = self.costs[row, action]
        reward = self.rewards[row, action]
        self.remaining.sub_(cost)
        self.episode_reward.add_(reward)
        self.observed[self.seed_index, row, action] = self.observed_true

        done = self.position.eq(self.length-1)
        next_position = (self.position+1).clamp(max=self.length-1)
        next_row = self.questions.index_select(1, next_position).squeeze(1)
        next_obs, next_legal = self.features(next_row, next_position)
        slot = self.steps.remainder(self.capacity).expand(self.n_seeds)
        self.obs[self.seed_index, slot] = obs
        self.actions[self.seed_index, slot] = action
        if self.potential_lines is not None:
            future_value = self.budget_value(next_obs).masked_fill(done, 0.0)
            reward = reward + self.settings["gamma"] * future_value - self.budget_value(obs)
        self.reward[self.seed_index, slot] = reward
        self.next_obs[self.seed_index, slot] = torch.where(done, 0.0, next_obs)
        self.next_mask[self.seed_index, slot] = torch.where(done, self.terminal_mask, next_legal)
        self.done[self.seed_index, slot] = done.expand(self.n_seeds)

    def learn(self):
        indices = self.batch_indices.index_select(1, self.position).squeeze(1)
        batch = self.seed_index[:, None], indices
        q = self.forward(self.online, self.obs[batch]).gather(2, self.actions[batch].unsqueeze(2)).squeeze(2)
        with torch.no_grad():
            next_values = self.forward(self.target, self.next_obs[batch])
            legal = self.next_mask[batch]
            if self.settings.get("double_dqn"):
                online_next = self.forward(self.online, self.next_obs[batch])
                actions = online_next.masked_fill(~legal, -torch.inf).argmax(dim=2, keepdim=True)
                next_best = next_values.gather(2, actions).squeeze(2)
            else:
                next_best = next_values.masked_fill(~legal, -torch.inf).amax(dim=2)
            target = self.reward[batch] + self.settings["gamma"] * next_best.masked_fill(self.done[batch], 0.0)
        losses = nn.functional.smooth_l1_loss(q, target, reduction="none").mean(1)
        # Summing seed losses keeps the gradient scale of each independent agent.
        losses.sum().backward()
        self.loss_total.add_(losses.detach())
        with torch.no_grad():
            norms = [weight.grad.flatten(1).norm(2, dim=1) for weight in self.online]
            norm = torch.stack(norms, dim=1).norm(2, dim=1)
            scale = (self.settings["gradient_clip_norm"] / (norm+1e-6)).clamp(max=1.0)
            for weight in self.online:
                weight.grad.mul_(scale.view(self.n_seeds, *((1,) * (weight.ndim-1))))
        self.optimizer.step()

    def tick(self, learn):
        self.rollout()
        if learn:
            self.learn()
        self.position.add_(1)
        self.steps.add_(1)

    def capture(self):
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(device=self.device)
        stream.wait_stream(current)
        # Warm up cuBLAS and initialize the fused Adam state before graph capture.
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.position.zero_()
                self.remaining.fill_(self.env.budget)
                self.optimizer.zero_grad(set_to_none=True)
                self.tick(True)
        current.wait_stream(stream)
        self.optimizer.zero_grad(set_to_none=True)
        rollout = torch.cuda.CUDAGraph()
        with torch.cuda.graph(rollout):
            self.tick(False)
        update = torch.cuda.CUDAGraph()
        with torch.cuda.graph(update):
            self.tick(True)
        # The warm-up updates are not part of the experiment.
        with torch.no_grad():
            for param, original in zip(self.online, self.target, strict=True):
                param.copy_(original)
            for state in self.optimizer.state.values():
                for tensor in state.values():
                    tensor.zero_()
            self.position.zero_()
            self.steps.zero_()
            self.observed.zero_()
        return rollout, update

    @torch.no_grad()
    def start_episode(self, questions, exploration, batch_indices):
        self.questions.copy_(torch.tensor(questions, dtype=torch.long))
        self.exploration.copy_(torch.tensor(exploration, dtype=torch.float32))
        self.batch_indices.copy_(torch.tensor(batch_indices, dtype=torch.long))
        self.position.zero_()
        self.remaining.fill_(self.env.budget)
        self.loss_total.zero_()
        self.episode_reward.zero_()

    @torch.no_grad()
    def sync_target(self):
        torch._foreach_copy_(self.target, list(self.online))

    @torch.no_grad()
    def episode_summary(self):
        return torch.stack((self.loss_total, self.episode_reward, self.observed[:, :, :self.skip].sum((1,2)))).cpu().tolist()

    @torch.no_grad()
    def snapshot(self, agents):
        parameters = [param.detach().cpu() for param in self.online]
        for seed, agent in enumerate(agents):
            agent.online.load_state_dict(dict(zip(
                self.parameter_names, (param[seed] for param in parameters), strict=True
            )))


def train_gpu(env, train, validation, config, config_sha256, out):
    """Train all three seeds in parallel on CUDA and save standard DQN checkpoints."""
    if not torch.cuda.is_available() or torch.device(config["device"]).type != "cuda":
        raise ValueError("Batched training requires the CUDA device.")
    settings = config["dqn"]
    end = config["training_episodes_per_seed"]
    validate_every = config["validate_every"]
    selection_every = config.get("selection_every", validate_every)
    if not 0 < validate_every <= selection_every <= end or selection_every % validate_every:
        raise ValueError("Checkpoint selection requires a recorded validation round.")
    if config["state_dim"] != env.state_dim or config["action_dim"] != env.action_dim:
        raise ValueError("The DQN config and replay dimensions differ.")

    out.mkdir(parents=True, exist_ok=True)
    agents = [DQNAgent(config, config_sha256=config_sha256, seed=seed, device=config["device"]) for seed in SEEDS]
    learner = CudaReplay(env, train, agents, config)
    episode_rng = [random.Random(seed) for seed in SEEDS]
    print(f"Parallel CUDA DQN started with {len(agents)} independent seeds.", flush=True)
    started = perf_counter()
    history = [[] for _ in agents]
    loss_history = [[] for _ in agents]
    chosen = [None for _ in agents]

    def validation_metrics(agent):
        metrics, _ = env.replay(validation, lambda obs, info, _: greedy_action(agent, obs[:3], info["action_mask"]))
        return {key: metrics[key] for key in env.metric_keys}

    def can_update(step):
        return (step > settings["warmup_env_steps"] and min(step, learner.capacity) >= learner.batch_size
                and step % settings["train_every_env_steps"] == 0)

    gradient_steps = 0
    dummy_batch = [0] * learner.batch_size
    row_indices = range(len(train))
    for episode in range(1, end+1):
        first = (episode-1)*learner.length + 1
        steps = range(first, first + learner.length)
        updates = [can_update(step) for step in steps]
        questions = [rng.sample(row_indices, learner.length) for rng in episode_rng]
        exploration = [
            [(agent.exploration_rng.random(), agent.exploration_rng.random()) for _ in steps]
            for agent in agents
        ]
        batch_indices = [
            [agent.replay_rng.sample(range(min(step, learner.capacity)), learner.batch_size) if update else dummy_batch
             for step, update in zip(steps, updates, strict=True)]
            for agent in agents
        ]
        learner.start_episode(questions, exploration, batch_indices)
        for update in updates:
            if update:
                learner.update_graph.replay()
                gradient_steps += 1
                if gradient_steps % settings["target_sync_gradient_steps"] == 0:
                    learner.sync_target()
            else:
                learner.rollout_graph.replay()
        total_loss, reward, coverage = learner.episode_summary()
        count = sum(updates)
        if not all(torch.isfinite(torch.tensor(total_loss))):
            raise FloatingPointError(f"Nonfinite DQN loss in episode {episode}.")
        for seed in SEEDS:
            loss_history[seed].append(dict(episode=episode, mean_loss=total_loss[seed]/count if count else None,
                                           updates=count, episode_reward=int(reward[seed]),
                                           distinct_observed_pairs=int(coverage[seed]),
                                           observation_coverage=coverage[seed]/(len(train)*env.skip)))

        if episode % validate_every == 0:
            learner.snapshot(agents)
            for seed, agent in enumerate(agents):
                metrics = validation_metrics(agent)
                record = dict(seed=seed, episode=episode, **metrics)
                history[seed].append(record)
                key = metrics["correct"], -metrics[env.spend_key], -episode
                if episode % selection_every == 0 and (chosen[seed] is None or key > chosen[seed][0]):
                    chosen[seed] = key, record
                    agent.env_steps, agent.gradient_steps = steps[-1], gradient_steps
                    agent.save(out / f"seed{seed}.pt", record)
            scores = [history[seed][-1]["correct"] for seed in SEEDS]
            print(f"CUDA DQN episode {episode}/{end}: validation {scores} ({perf_counter()-started:.1f}s)", flush=True)

    selected = []
    for seed, agent in enumerate(agents):
        record = agent.load(out / f"seed{seed}.pt", config)
        if record != chosen[seed][1] or validation_metrics(agent) != {name: record[name] for name in env.metric_keys}:
            raise ValueError(f"Validation changed after restoring seed {seed}.")
        selected.append(record)
        (out / f"seed{seed}_history.json").write_text(json.dumps(history[seed], indent=2)+"\n", encoding="utf-8")
        (out / f"seed{seed}_loss.json").write_text(json.dumps(loss_history[seed], indent=2)+"\n", encoding="utf-8")
        print(f"DQN seed {seed}: selected episode {record['episode']}, accuracy {record['accuracy']:.4f}", flush=True)
    return {**{name: mean(record[name] for record in selected) for name in env.metric_keys}, "seeds": selected}
