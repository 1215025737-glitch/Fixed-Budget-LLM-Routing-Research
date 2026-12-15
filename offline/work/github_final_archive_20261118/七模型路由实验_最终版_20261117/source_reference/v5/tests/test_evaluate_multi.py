import csv
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from src.evaluate_multi import evaluate_policy, load_validation_inputs


ROOT = Path(__file__).resolve().parents[1]


class SeededPolicy:
    def __init__(self):
        self.seeds = []
        self.random = random.Random()

    def reset(self, seed):
        self.seeds.append(seed)
        self.random.seed(seed)

    def act(self, obs, info):
        assert isinstance(obs, tuple) and len(obs) == 3
        assert set(info) == {"remaining_budget", "remaining_requests", "action_mask"}
        legal = [i for i, allowed in enumerate(info["action_mask"]) if allowed]
        # The policy may modify its copy without affecting the environment.
        info["action_mask"][:] = []
        return self.random.choice(legal)


class EvaluatePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.manifest, cls.config = load_validation_inputs()

    def evaluate(self, policy, destination, *, seed=None, method="fixed_0", **kwargs):
        return evaluate_policy(
            self.records, self.manifest, self.config, policy, seed, destination, method, **kwargs
        )

    def test_frozen_validation_outputs_are_reproducible_and_reconcile(self):
        with TemporaryDirectory() as directory:
            first_path = Path(directory) / "first"
            second_path = Path(directory) / "second"
            policy = SeededPolicy()
            rows = self.evaluate(policy, first_path, seed=2, method="uniform_affordable")
            repeated = self.evaluate(
                SeededPolicy(), second_path, seed=2, method="uniform_affordable"
            )
            self.assertEqual(rows, repeated)
            self.assertEqual(policy.seeds, [2_000_006 + i for i in range(20)])
            for filename in ("episodes.csv", "steps.jsonl", "run.json"):
                self.assertEqual(
                    (first_path / filename).read_bytes(), (second_path / filename).read_bytes()
                )

            schema_path = ROOT / "interfaces" / "episode_result.schema.json"
            schema = json.loads(schema_path.read_bytes())
            run = json.loads((first_path / "run.json").read_bytes())
            self.assertEqual(run["policy_seed"], 2)
            self.assertIn("1000003", run["episode_seed_rule"])
            protocol = ROOT / "artifacts" / "protocol"
            input_paths = {
                "config_sha256": ROOT / "config_frozen.json",
                "protocol_sha256": protocol / "protocol_manifest.json",
                "manifest_sha256": protocol / "val_episodes.json",
            }
            for field, path in input_paths.items():
                self.assertEqual(run[field], sha256(path.read_bytes()).hexdigest())

            csv_path = first_path / "episodes.csv"
            with csv_path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, schema["required"])
                exported = list(reader)
            self.assertEqual(len(exported), 20)
            traces = [
                json.loads(line) for line in (first_path / "steps.jsonl").read_bytes().splitlines()
            ]
            self.assertEqual(len(traces), 2000)
            for i, (episode, summary) in enumerate(zip(self.manifest["episodes"], rows, strict=True)):
                steps = traces[i * 100:(i + 1) * 100]
                self.assertEqual(
                    [step["sample_id"] for step in steps], episode["sample_ids"]
                )
                self.assertEqual([step["request_index"] for step in steps], list(range(100)))
                self.assertEqual(
                    [step["remaining_requests_after"] for step in steps], list(range(99, -1, -1))
                )
                self.assertTrue(all(step["episode_id"] == episode["episode_id"] for step in steps))
                self.assertEqual(float(exported[i]["spent_cost"]), summary["spent_cost"])
                self.assertEqual(summary["spent_cost"], sum(step["cost"] for step in steps))
                self.assertEqual(
                    summary["spent_cost"] + summary["remaining_budget"], self.config["budget"]
                )
                self.assertEqual(summary["total_reward"], sum(step["reward"] for step in steps))
                self.assertEqual(summary["reward_per_request"], summary["total_reward"] / 100)
                self.assertEqual(summary["answered_count"] + summary["skip_count"], 100)
                self.assertEqual(summary["coverage"], summary["answered_count"] / 100)
                self.assertEqual(
                    sum(summary[f"action_{action}_count"] for action in range(7)),
                    summary["answered_count"],
                )

    def test_all_skips_leave_undefined_score_and_blank_csv_field(self):
        class SkipPolicy(SeededPolicy):
            def act(self, obs, info):
                return len(info["action_mask"]) - 1

        with TemporaryDirectory() as directory:
            destination = Path(directory) / "skips"
            results = self.evaluate(SkipPolicy(), destination)
            row = results[0]
            self.assertEqual(row["skip_count"], 100)
            self.assertEqual(row["answered_count"], 0)
            self.assertEqual(row["remaining_budget"], self.config["budget"])
            self.assertEqual(row["total_reward"], 0.0)
            self.assertIsNone(row["score_per_answered"])
            with (destination / "episodes.csv").open(encoding="utf-8", newline="") as stream:
                exported = next(csv.DictReader(stream))
            self.assertEqual(exported["score_per_answered"], "")
            self.assertEqual(exported["checkpoint_sha256"], "")
            self.assertEqual(exported["training_seed"], "")
            self.assertEqual(exported["policy_seed"], "")
            step = json.loads((destination / "steps.jsonl").read_bytes().splitlines()[0])
            self.assertIsNone(step["model_id"])
            self.assertEqual((step["cost"], step["reward"]), (0.0, 0.0))

    def test_illegal_action_does_not_publish_results(self):
        class IllegalPolicy(SeededPolicy):
            def act(self, obs, info):
                return 0 if info["remaining_requests"] == 100 else False

        with TemporaryDirectory() as directory:
            destination = Path(directory) / "illegal"
            with self.assertRaisesRegex(ValueError, "val_00 request 1:"):
                self.evaluate(IllegalPolicy(), destination)
            self.assertFalse(destination.exists())

    def test_existing_output_directory_is_preserved(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "existing"
            destination.mkdir()
            (destination / "episodes.csv").write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                self.evaluate(SeededPolicy(), destination)
            self.assertEqual((destination / "episodes.csv").read_bytes(), b"keep")

    def test_metrics_only_and_checkpoint_hash(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            checkpoint.write_bytes(b"checkpoint metadata fixture")
            rows = self.evaluate(
                SeededPolicy(), None, seed=1, method="dqn",
                training_seed=2, checkpoint_path=checkpoint,
            )
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows[0]["training_seed"], 2)
            self.assertEqual(rows[0]["checkpoint_sha256"], sha256(checkpoint.read_bytes()).hexdigest())
            self.assertIsNone(rows[0]["manifest_sha256"])
            self.assertEqual(list(Path(directory).iterdir()), [checkpoint])

    def test_modified_manifest_cannot_be_logged_as_frozen(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "modified"
            manifest = {**self.manifest, "episodes": self.manifest["episodes"][::-1]}
            with self.assertRaisesRegex(ValueError, "differs from the frozen files"):
                evaluate_policy(
                    self.records, manifest, self.config, SeededPolicy(), 1, destination,
                    "uniform_affordable",
                )
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
