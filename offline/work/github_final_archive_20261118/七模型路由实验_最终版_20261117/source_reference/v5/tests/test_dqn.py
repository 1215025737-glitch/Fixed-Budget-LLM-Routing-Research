from copy import deepcopy
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from src.dqn_agent import DQNAgent, Transition, td_targets
from src.evaluate_multi import DEFAULT_CONFIG, DEFAULT_PROTOCOL, load_validation_inputs
from src.train_dqn import evaluate_validation, load_training_records
from tools.protocol_lib import digest, load_json


class DQNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_json(DEFAULT_CONFIG)
        cls.config_sha = digest(DEFAULT_CONFIG.read_bytes())

    def make_agent(self, config=None, *, seed=0, config_sha=None):
        return DQNAgent(
            self.config if config is None else config,
            config_sha256=self.config_sha if config_sha is None else config_sha,
            seed=seed, device="cpu",
        )

    def test_greedy_and_exploration_apply_mask(self):
        agent = self.make_agent()
        other = self.make_agent()
        with torch.no_grad():
            for weight in agent.online.parameters():
                weight.zero_()
            agent.online[-1].bias.copy_(torch.tensor([100., 20., 30., 0., 0., 0., 0., -5.]))
        obs = (1., 1., 0.3)
        mask = [False, True, True, False, False, False, False, True]
        before = agent.exploration_rng.getstate()
        self.assertEqual(agent.act(obs, mask, epsilon=0.0), 2)
        self.assertEqual(agent.exploration_rng.getstate(), before)
        choices = [agent.act(obs, mask, epsilon=1.0) for _ in range(100)]
        self.assertEqual(set(choices), {1, 2, 7})
        self.assertEqual(choices, [other.act(obs, mask, epsilon=1.0) for _ in range(100)])

    def test_targets_ignore_illegal_actions_and_terminal_bootstrap(self):
        rewards = torch.tensor([1., 1., 0.])
        done = torch.tensor([False, True, True])
        next_values = torch.tensor([[100., 2., -3.], [10., 20., 30.], [40., 50., 60.]])
        next_masks = torch.tensor([[False, True, True], [False, False, True], [False] * 3])
        self.assertTrue(torch.equal(
            td_targets(rewards, done, next_values, next_masks, gamma=1.0),
            torch.tensor([3., 1., 0.]),
        ))

    def test_replay_warmup_updates_and_target_sync(self):
        setup = deepcopy(self.config)
        setup["dqn"].update(warmup_env_steps=2, batch_size=2, replay_capacity=3,
                            target_sync_gradient_steps=2)
        agent = self.make_agent(setup)
        target_initial = tuple(weight.detach().clone() for weight in agent.target.parameters())
        obs = (1., 1., 0.5)
        next_obs = (0.5, 0.5, 0.2)
        mask = [True] * 7 + [True]
        for _ in range(2):
            agent.store(obs, 1, 1., next_obs, False, mask)
            self.assertEqual(agent.learn(), {})
        self.assertIsInstance(agent.replay[0], Transition)
        self.assertEqual(agent.replay[0].next_mask, tuple(mask))
        agent.store(obs, 1, 1., next_obs, False, mask)
        row = agent.learn()
        self.assertEqual(row["gradient_step"], 1)
        self.assertTrue(torch.isfinite(torch.tensor(row["loss"])))
        self.assertEqual(agent.learn(), {})
        self.assertTrue(any(
            not torch.equal(online, previous)
            for online, previous in zip(agent.online.parameters(), target_initial)
        ))
        self.assertTrue(all(
            torch.equal(target, previous)
            for target, previous in zip(agent.target.parameters(), target_initial)
        ))

        agent.store(obs, 7, 0., (0., 0., 0.), True, [False] * 7 + [True])
        self.assertEqual(agent.learn()["gradient_step"], 2)
        self.assertEqual(len(agent.replay), 3)
        self.assertEqual(agent.replay[0].action, 7)
        self.assertTrue(agent.replay[0].done)
        for target, online in zip(agent.target.parameters(), agent.online.parameters()):
            self.assertTrue(torch.equal(target, online))
            self.assertFalse(target.requires_grad)
            self.assertIsNone(target.grad)

    def test_epsilon_decay(self):
        agent = self.make_agent()
        self.assertEqual(agent.epsilon(), 1.0)
        agent.env_steps = 3000
        self.assertAlmostEqual(agent.epsilon(), 0.8575)
        agent.env_steps = 30000
        self.assertEqual(agent.epsilon(), 0.05)

    def test_checkpoint_reload_checks_config_hash_and_order(self):
        agent = self.make_agent()
        obs = (1., 1., 0.2)
        expected = agent.q_values(obs)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            agent.save(path, {"validation": {"episode": 25}})
            restored = self.make_agent(seed=1)
            self.assertFalse(torch.equal(restored.q_values(obs), expected))
            self.assertEqual(restored.load(path, self.config), {"validation": {"episode": 25}})
            self.assertTrue(torch.equal(restored.q_values(obs), expected))
            altered = deepcopy(self.config)
            altered["models"].reverse()
            with self.assertRaisesRegex(ValueError, "configuration or action order"):
                self.make_agent(altered).load(path, altered)
            with self.assertRaisesRegex(ValueError, "configuration or action order"):
                self.make_agent(config_sha="0" * 64).load(path, self.config)

    def test_validation_leaves_training_state_and_random_streams_intact(self):
        agent = self.make_agent()
        agent.store((1., 1., 0.2), 7, 0., (1., 0., 0.), True, [False] * 7 + [True])
        records, manifest, _ = load_validation_inputs()
        replay_before = agent.replay.copy()
        model_before = {
            name: tensor.clone() for name, tensor in agent.online.state_dict().items()
        }
        exploration_before = agent.exploration_rng.getstate()
        replay_rng_before = agent.replay_rng.getstate()
        python_before = random.getstate()
        torch_before = torch.random.get_rng_state()
        rows = evaluate_validation(agent, records, manifest)
        self.assertEqual(len(rows), 20)
        self.assertEqual(agent.replay, replay_before)
        self.assertEqual((agent.env_steps, agent.gradient_steps), (1, 0))
        self.assertEqual(agent.exploration_rng.getstate(), exploration_before)
        self.assertEqual(agent.replay_rng.getstate(), replay_rng_before)
        self.assertEqual(random.getstate(), python_before)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_before))
        for name, tensor in agent.online.state_dict().items():
            self.assertTrue(torch.equal(tensor, model_before[name]))

    def test_training_and_validation_read_only_their_own_data_files(self):
        original_read = Path.read_bytes
        data_files = []

        def observe_read(path):
            if path.suffix == ".jsonl":
                data_files.append(path.name)
            return original_read(path)

        with patch.object(Path, "read_bytes", observe_read):
            training = load_training_records(DEFAULT_PROTOCOL / "protocol_manifest.json")
            validation, _, _ = load_validation_inputs()
        self.assertEqual(data_files, ["train.jsonl", "val.jsonl"])
        self.assertEqual(len(training), 6025)
        self.assertTrue({str(row["sample_id"]) for row in training}.isdisjoint(validation))


if __name__ == "__main__":
    unittest.main()
