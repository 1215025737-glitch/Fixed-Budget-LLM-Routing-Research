"""Real validation-data integration checks, using temporary diagnostic outputs only."""
from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import tune_mixture as tm
from src.evaluate_multi import evaluate_policy


class Stage34IntegrationTests(unittest.TestCase):
    def test_real_shared_evaluator_owns_new_output_directory(self):
        # Two candidates here are an integration check, not the formal 71-candidate selection.
        inputs = tm.load_inputs(ROOT)
        inputs = dict(inputs, candidates=inputs['candidates'][:2])
        observed = []
        def actual_evaluator(*args, **kwargs):
            destination = Path(args[5])
            self.assertFalse(destination.exists(), 'The evaluator must create its own new run directory.')
            rows = evaluate_policy(*args, **kwargs)
            for filename in ('episodes.csv', 'steps.jsonl', 'run.json'):
                self.assertTrue((destination / filename).exists())
            observed.append((args[4], len(rows)))
            return rows
        original_read = Path.read_bytes
        def guard(path, *args, **kwargs):
            if path.name == 'test.jsonl':
                raise AssertionError('Integration check must not read test scores.')
            return original_read(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'temporary_two_candidate_diagnostic'
            with patch.object(Path, 'read_bytes', guard), contextlib.redirect_stdout(io.StringIO()):
                selected = tm.tune(inputs, target, actual_evaluator)
            self.assertEqual(observed, [(0, 20), (1, 20), (2, 20)] * 2)
            self.assertEqual(selected['candidate_count'], 2)
            self.assertEqual(selected['status'], 'selected_on_validation_only')
            self.assertFalse((target / 'FAILED.json').exists())
            self.assertEqual(len(json.loads((target / 'candidate_summary.json').read_text(encoding='utf-8'))), 2)
            self.assertEqual(len((target / 'validation_episodes_with_candidate.jsonl')
                                 .read_text(encoding='utf-8').splitlines()), 120)


if __name__ == '__main__':
    unittest.main()
