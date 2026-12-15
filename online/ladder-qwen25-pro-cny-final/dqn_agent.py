"""Masked DQN for the finite-horizon budget routing environment."""

from copy import deepcopy
from pathlib import Path
import random
from typing import NamedTuple

import torch
from torch import nn


class Transition(NamedTuple):
    obs: tuple[float, ...]
    action: int
    reward: float
    next_obs: tuple[float, ...]
    done: bool
    next_mask: tuple[bool, ...]


def td_targets(rewards, done, next_q, next_masks, gamma):
    best_legal = next_q.masked_fill(~next_masks, -torch.inf).amax(dim=1)
    return rewards + gamma * best_legal.masked_fill(done, 0.0)


class DQNAgent:
    """Train an online Q-network and save checkpoints for inference."""

    def __init__(self, config, *, config_sha256: str, seed: int, device: str):
        self.config = deepcopy(config)
        self.config_sha256 = config_sha256
        self.device = torch.device(device)
        self.settings = self.config["dqn"]
        self.seed = seed
        self.state_dim = self.config["state_dim"]
        self.action_dim = self.config["action_dim"]
        self.exploration_rng = random.Random(f"dqn-exploration:{seed}")
        self.replay_rng = random.Random(f"dqn-replay:{seed}")

        if (self.settings["activation"], self.settings["optimizer"], self.settings["loss"]) != (
            "ReLU", "Adam", "SmoothL1/Huber"
        ):
            raise ValueError("Unsupported DQN activation, optimizer or loss")
        dimensions = [self.state_dim, *self.settings["hidden_sizes"], self.action_dim]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            layers = []
            for index, (inputs, outputs) in enumerate(zip(dimensions, dimensions[1:])):
                layers.append(nn.Linear(inputs, outputs))
                if index < len(dimensions) - 2:
                    layers.append(nn.ReLU())
            self.online = nn.Sequential(*layers).to(self.device)
        self.target = deepcopy(self.online).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.settings["learning_rate"])
        self.loss_fn = nn.SmoothL1Loss()
        self.replay: list[Transition] = []
        self.env_steps = 0
        self.gradient_steps = 0
        self._last_update_env_step = 0

    def epsilon(self) -> float:
        progress = min(self.env_steps / self.settings["epsilon_decay_env_steps"], 1.0)
        start, end = self.settings["epsilon_start"], self.settings["epsilon_end"]
        return start * (1.0 - progress) + end * progress

    @torch.inference_mode()
    def q_values(self, obs):
        return self.online(torch.as_tensor(obs, dtype=torch.float32, device=self.device))

    def act(self, obs, action_mask, epsilon) -> int:
        if len(action_mask) != self.action_dim:
            raise ValueError("The mask length must match the number of actions")
        legal = [index for index, allowed in enumerate(action_mask) if allowed]
        if not legal:
            raise ValueError("At least one action must be legal")
        if epsilon > 0 and self.exploration_rng.random() < epsilon:
            return self.exploration_rng.choice(legal)

        mask = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
        return int(self.q_values(obs).masked_fill(~mask, -torch.inf).argmax().item())

    def store(self, obs, action, reward, next_obs, done, next_action_mask) -> None:
        next_mask = tuple(next_action_mask)
        if len(next_mask) != self.action_dim or (not done and not any(next_mask)):
            raise ValueError("A nonterminal transition requires a valid next-action mask")
        transition = Transition(tuple(obs), action, reward, tuple(next_obs), done, next_mask)
        capacity = self.settings["replay_capacity"]
        if len(self.replay) < capacity:
            self.replay.append(transition)
        else:
            self.replay[self.env_steps % capacity] = transition
        self.env_steps += 1

    def learn(self) -> dict:
        settings = self.settings
        batch_size = settings["batch_size"]
        if (
            self.env_steps <= settings["warmup_env_steps"]
            or len(self.replay) < batch_size
            or self.env_steps % settings["train_every_env_steps"] != 0
            or self.env_steps == self._last_update_env_step
        ):
            return {}

        batch = Transition(*zip(*self.replay_rng.sample(self.replay, batch_size)))
        obs = torch.tensor(batch.obs, dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch.action, dtype=torch.long, device=self.device)
        rewards = torch.tensor(batch.reward, dtype=torch.float32, device=self.device)
        next_obs = torch.tensor(batch.next_obs, dtype=torch.float32, device=self.device)
        done = torch.tensor(batch.done, dtype=torch.bool, device=self.device)
        masks = torch.tensor(batch.next_mask, dtype=torch.bool, device=self.device)

        q = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target = td_targets(rewards, done, self.target(next_obs), masks, settings["gamma"])

        loss = self.loss_fn(q, target)
        loss_value = loss.item()
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Nonfinite DQN loss at environment step {self.env_steps}")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.online.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True
        )
        self.optimizer.step()
        self._last_update_env_step = self.env_steps
        self.gradient_steps += 1
        if self.gradient_steps % settings["target_sync_gradient_steps"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return {"loss": loss_value, "gradient_step": self.gradient_steps}

    def save(self, path, metadata) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        payload = {
            "format_version": 1,
            "config": self.config,
            "config_sha256": self.config_sha256,
            "state_version": self.config["state_version"],
            "models": self.config["models"],
            "costs": self.config["costs"],
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "training_seed": self.seed,
            "env_steps": self.env_steps,
            "gradient_steps": self.gradient_steps,
            "metadata": metadata,
            "online": self.online.state_dict(),
        }
        torch.save(payload, temporary)
        temporary.replace(path)

    def load(self, path, expected_config) -> dict:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unknown DQN checkpoint format")
        if (
            expected_config != self.config
            or payload["config"] != self.config
            or payload["config_sha256"] != self.config_sha256
            or any(payload[key] != self.config[key] for key in (
                "state_version", "models", "costs", "state_dim", "action_dim"
            ))
        ):
            raise ValueError("Checkpoint configuration or action order does not match")
        self.online.load_state_dict(payload["online"])
        self.online.eval()
        return payload["metadata"]


class GreedyDQNPolicy:
    """Adapt the network to the shared evaluator without consuming training randomness."""

    def __init__(self, agent):
        self.agent = agent

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs, info) -> int:
        return self.agent.act(obs, info["action_mask"], epsilon=0.0)
