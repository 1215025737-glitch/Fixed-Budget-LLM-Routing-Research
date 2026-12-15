import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.text_prediction_inputs import load_prediction_split
from tools.protocol_lib import digest


class PredictionInputTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "train.jsonl"
        self.predictions = self.root / "predictions.jsonl"
        self.manifest = self.root / "manifest.json"
        self.proposal_sha = "a" * 64
        self.source.write_bytes(b'{"sample_id":"q1"}\n{"sample_id":"q2"}\n')
        sha = digest(self.source.read_bytes())
        self.protocol = {"source_sha256": {"train": sha}}
        self.proposal = {
            "models": [f"model{i}" for i in range(7)],
            "source": {"train_rows": 2, "train_sha256": sha},
            "predictor_feature_version": "tfidf_lr_pred7_oof_v1",
            "predictor": {"folds": 3, "fold_seed": 1601},
        }

    def write_predictions(self, *, rows=None, **overrides):
        if rows is None:
            rows = [
                {"sample_id": "q2", "predicted_scores": [0.25] * 7},
                {"sample_id": "q1", "predicted_scores": [0.75] * 7},
            ]
        content = "".join(json.dumps(row) + "\n" for row in rows).encode()
        self.predictions.write_bytes(content)
        self.manifest.write_text(json.dumps({
            "status": "PILOT_NOT_FROZEN_FOR_FINAL_TRAINING",
            "split": "train", "models": self.proposal["models"],
            "source_train_sha256": self.proposal["source"]["train_sha256"],
            "extension_config_sha256": self.proposal_sha,
            "prediction_sha256": digest(content), "row_count": 2, "test_read": False,
            "prediction_source": "out_of_fold", "feature_version": "tfidf_lr_pred7_oof_v1",
            "fold_count": 3, "fold_seed": 1601, "validation_read": False,
            "input_fields": ["question"],
            **overrides,
        }), encoding="utf-8")

    def load(self):
        return load_prediction_split(
            self.source, self.predictions, self.manifest, self.proposal,
            self.proposal_sha, self.protocol, "train",
        )

    def test_joins_by_id_even_when_row_order_differs(self):
        self.write_predictions()
        loaded = self.load()
        self.assertFalse(loaded.source_order_matches)
        self.assertEqual(loaded.predictions_by_id["q1"], (0.75,) * 7)
        self.assertEqual(loaded.manifest_sha256, digest(self.manifest.read_bytes()))

    def test_rejects_prediction_sha_mismatch(self):
        self.write_predictions(prediction_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "prediction_sha256"):
            self.load()

    def test_rejects_changed_model_order_and_training_source(self):
        for overrides in (
            {"models": self.proposal["models"][::-1]}, {"prediction_source": "full_train_fit"},
            {"test_read": True},
        ):
            with self.subTest(overrides=overrides):
                self.write_predictions(**overrides)
                with self.assertRaises(ValueError):
                    self.load()

    def test_rejects_duplicate_and_mismatched_ids(self):
        for second in ("q1", "q3"):
            self.write_predictions(rows=[
                {"sample_id": "q1", "predicted_scores": [0.5] * 7},
                {"sample_id": second, "predicted_scores": [0.5] * 7},
            ])
            with self.assertRaisesRegex(ValueError, "duplicate sample_id|sample IDs differ"):
                self.load()

    def test_rejects_reward_fields_and_invalid_probability(self):
        for row in (
            {"sample_id": "q2", "predicted_scores": [0.5] * 7, "scores": {}},
            {"sample_id": "q2", "predicted_scores": [float("nan")] * 7},
        ):
            self.write_predictions(rows=[{"sample_id": "q1", "predicted_scores": [0.5] * 7}, row])
            with self.assertRaisesRegex(ValueError, "unexpected fields|invalid prediction vector"):
                self.load()


if __name__ == "__main__":
    unittest.main()
