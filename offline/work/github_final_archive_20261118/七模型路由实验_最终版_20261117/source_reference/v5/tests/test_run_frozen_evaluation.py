import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import run_frozen_evaluation as runner
from src.summarize_results import load_context


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "handoff/final_run_plan.pending.json"
EXAMPLE = ROOT / "handoff/A07.pending.example.json"


class FrozenEvaluationTests(unittest.TestCase):
    def test_validation_check_only_reads_no_test_data_and_calls_no_policy(self):
        read = Path.read_bytes

        def guarded(path):
            self.assertNotEqual(path.name, "test.jsonl")
            return read(path)

        with patch.object(Path, "read_bytes", guarded), patch.object(
            runner, "evaluate_policy", side_effect=AssertionError("Unexpected scoring")
        ):
            self.assertIsNone(runner.run_matrix(ROOT, "val", PLAN, check_only=True))

    def test_pending_a07_blocks_test_before_reading_held_out_data(self):
        context = load_context(ROOT, "test")
        context["agreements"]["final_test_A07"] = json.loads(EXAMPLE.read_bytes())["final_test_A07"]
        read = Path.read_bytes

        def guarded(path):
            self.assertNotEqual(path.name, "test.jsonl")
            self.assertNotEqual(path.suffix, ".pt")
            return read(path)

        with (
            patch.object(runner, "load_context", return_value=context),
            patch.object(Path, "read_bytes", guarded),
            patch.object(runner, "evaluate_policy", side_effect=AssertionError("Unexpected scoring")),
        ):
            for check_only in (False, True):
                with self.subTest(check_only=check_only), TemporaryDirectory() as temporary:
                    destination = Path(temporary) / "test-run"
                    with self.assertRaisesRegex(ValueError, "blocked by A07"):
                        runner.run_matrix(ROOT, "test", PLAN, destination, check_only=check_only)
                    self.assertFalse(destination.exists())

    def test_frozen_file_hash_mismatches_are_rejected(self):
        read = Path.read_bytes
        for name in ("best.pt", "mixture_weights.json", "val_episodes.json", "test_episodes.json"):
            with self.subTest(name=name):
                def tampered(path):
                    original = read(path)
                    return original + b"\n" if path.name == name else original

                with patch.object(Path, "read_bytes", tampered):
                    with self.assertRaisesRegex(ValueError, f"[Hh]ash|SHA-256.*{name}"):
                        runner.preflight(ROOT, "val", PLAN)

    def test_test_sha_is_compared_before_parsing_even_with_matching_approval(self):
        # Exercise the approved branch with an in-memory approval and invalid data bytes.
        context = load_context(ROOT, "test")
        proposed = json.loads(EXAMPLE.read_bytes())["final_test_A07"]
        context["agreements"]["final_test_A07"] = {
            **proposed, "confirmed_by_A": True, "confirmed_by_B": True,
            "confirmed_at": "2000-01-01T00:00:00+00:00",
        }
        read = Path.read_bytes

        def tampered(path):
            return b"not valid json" if path.name == "test.jsonl" else read(path)

        with patch.object(runner, "load_context", return_value=context), patch.object(
            Path, "read_bytes", tampered
        ):
            with self.assertRaisesRegex(ValueError, "test data SHA-256"):
                runner.preflight(ROOT, "test", PLAN)

        context["agreements"]["final_test_A07"]["mixture_weights_sha256"] = "0" * 64
        with patch.object(runner, "load_context", return_value=context):
            with self.assertRaisesRegex(ValueError, "A07 mixture weights differ"):
                runner.preflight(ROOT, "test", PLAN)

    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as temporary:
            destination = Path(temporary)
            marker = destination / "existing.txt"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                runner.run_matrix(ROOT, "val", PLAN, destination)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_missing_manifest_sample_id_is_rejected(self):
        manifest = {"split": "test", "episodes": [{"sample_ids": ["q1"]}], "unused_rows": 0}
        with self.assertRaisesRegex(ValueError, "sample ID not found: q1"):
            runner.load_split_records(b'{"sample_id":"q2"}\n', manifest)


if __name__ == "__main__":
    unittest.main()
