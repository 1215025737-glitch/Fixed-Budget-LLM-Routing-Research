"""Validate the author-delivered train and development prediction files."""

from dataclasses import dataclass
import json
from pathlib import Path

from src.prediction_routing_env import MODEL_COUNT, PREDICTION_STATE_VERSION
from tools.protocol_lib import digest


@dataclass
class PredictionSplit:
    records_by_id: dict[str, dict]
    predictions_by_id: dict[str, tuple[float, ...]]
    manifest: dict
    manifest_sha256: str
    source_order_matches: bool


def _index(rows, label):
    result = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{label}: expected a nonempty sample_id")
        if sample_id in result:
            raise ValueError(f"{label}: duplicate sample_id {sample_id}")
        result[sample_id] = row
    return result


def _jsonl(payload):
    return (json.loads(line) for line in payload.decode("utf-8-sig").splitlines() if line.strip())


def load_prediction_split(
    source_path: Path,
    prediction_path: Path,
    manifest_path: Path,
    proposal: dict,
    proposal_sha256: str,
    protocol: dict,
    split: str,
) -> PredictionSplit:
    if split not in ("train", "val"):
        raise ValueError("This loader operates on train and validation only")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    train_sha = protocol["source_sha256"]["train"]
    source_sha = protocol["source_sha256"][split]
    source = source_path.read_bytes()
    predictions = prediction_path.read_bytes()
    expected = {
        "split": split,
        "models": proposal["models"],
        "source_train_sha256": train_sha,
        "extension_config_sha256": proposal_sha256,
        "prediction_sha256": digest(predictions),
        "test_read": False,
    }
    if split == "train":
        expected.update(
            prediction_source="out_of_fold",
            feature_version=proposal["predictor_feature_version"],
            fold_count=proposal["predictor"]["folds"],
            fold_seed=proposal["predictor"]["fold_seed"],
            validation_read=False,
            input_fields=["question"],
        )
    else:
        expected.update(
            prediction_source="full_train_fit",
            source_split_sha256=source_sha,
            fit_rows=proposal["source"]["train_rows"],
            inference_fields=["question"],
            validation_labels_used_for_predictor_fit=False,
        )
    for field, value in expected.items():
        if field not in manifest or manifest[field] != value:
            raise ValueError(f"{split}: manifest mismatch for {field}")
    if digest(source) != source_sha or proposal["source"]["train_sha256"] != train_sha:
        raise ValueError(f"{split}: source data SHA-256 differs from the v5 protocol")

    expected_count = proposal["source"]["train_rows"] if split == "train" else 2008
    source_rows = _index(_jsonl(source), f"{split} source")
    prediction_rows = _index(_jsonl(predictions), f"{split} predictions")
    if source_rows.keys() != prediction_rows.keys():
        raise ValueError(f"{split}: prediction and source sample IDs differ")
    if len(source_rows) != manifest["row_count"] or len(source_rows) != expected_count:
        raise ValueError(f"{split}: prediction row count mismatch")

    probabilities = {}
    for sample_id, row in prediction_rows.items():
        if set(row) != {"sample_id", "predicted_scores"}:
            raise ValueError(f"{split}: prediction record has unexpected fields for {sample_id}")
        values = row["predicted_scores"]
        if (
            not isinstance(values, list)
            or len(values) != MODEL_COUNT
            or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values)
        ):
            raise ValueError(f"{split}: invalid prediction vector for {sample_id}")
        probabilities[sample_id] = tuple(map(float, values))

    return PredictionSplit(
        source_rows, probabilities, manifest, digest(manifest_bytes),
        list(source_rows) == list(prediction_rows),
    )


def load_delivery(root: Path, delivery: Path):
    protocol_path = root / "artifacts/protocol/protocol_manifest.json"
    protocol = json.loads(protocol_path.read_bytes())
    base_config = (root / "config_frozen.json").read_bytes()
    if digest(base_config) != protocol["config_sha256"]:
        raise ValueError("The v5 configuration differs from its protocol")
    config = json.loads(base_config)

    proposal_path = delivery / "extension_config.proposed.json"
    proposal_bytes = proposal_path.read_bytes()
    proposal_sha = digest(proposal_bytes)
    if proposal_sha != digest((root / "artifacts/text-routing/extension_config.proposed.json").read_bytes()):
        raise ValueError("A's proposal differs from the B1 proposal")
    proposal = json.loads(proposal_bytes)
    for field in ("models", "costs", "budget", "episode_length", "action_dim", "train_seeds"):
        if proposal[field] != config[field]:
            raise ValueError(f"The proposed extension differs from v5 for {field}")
    if (
        proposal["base_config_sha256"] != protocol["config_sha256"]
        or proposal["proposed_state_version"] != PREDICTION_STATE_VERSION
        or proposal["state_dim"] != 3 + MODEL_COUNT
    ):
        raise ValueError("The proposed observation interface does not match B1")

    train = load_prediction_split(
        root / "data/train.jsonl", delivery / "train_oof_predictions.jsonl",
        delivery / "prediction_manifest.json", proposal, proposal_sha, protocol, "train",
    )
    val = load_prediction_split(
        root / "data/val.jsonl", delivery / "val_text_predictions.jsonl",
        delivery / "val_text_manifest.json", proposal, proposal_sha, protocol, "val",
    )
    if train.records_by_id.keys() & val.records_by_id.keys():
        raise ValueError("Train and validation sample IDs overlap")

    manifest_path = protocol_path.with_name("val_episodes.json")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = digest(manifest_bytes)
    if manifest_sha != protocol["files"]["val_episodes.json"]:
        raise ValueError("The validation episode manifest changed")
    val_manifest = json.loads(manifest_bytes)
    episodes = val_manifest["episodes"]
    ids = [sample_id for episode in episodes for sample_id in episode["sample_ids"]]
    if (
        val_manifest["split"] != "val"
        or val_manifest["source_sha256"] != protocol["source_sha256"]["val"]
        or len(episodes) != config["evaluation_episodes"]
        or any(len(ep["sample_ids"]) != config["episode_length"] for ep in episodes)
        or len(ids) != len(set(ids))
        or any(sample_id not in val.records_by_id for sample_id in ids)
    ):
        raise ValueError("The validation episode manifest does not match the prediction index")

    config.update(
        status="DEVELOPMENT_PILOT_SMOKE",
        version="text-routing-pilot-smoke-v1",
        state_dim=proposal["state_dim"],
        state_version=proposal["proposed_state_version"],
        state_features=proposal["state_order"],
        dqn=proposal["dqn_initial_settings"],
        scope="prediction_integration_smoke",
        notes=["Pilot predictions for interface development. Validation metrics are exploratory."],
    )
    provenance = {
        "status": config["status"],
        "extension_proposal_sha256": proposal_sha,
        "base_config_sha256": protocol["config_sha256"],
        "base_protocol_sha256": digest(protocol_path.read_bytes()),
        "validation_episode_manifest_sha256": manifest_sha,
        "train": {
            "rows": len(train.records_by_id), "manifest_sha256": train.manifest_sha256,
            "prediction_sha256": train.manifest["prediction_sha256"],
            "status": train.manifest["status"], "declared_source": train.manifest["prediction_source"],
            "source_order_matches": train.source_order_matches,
        },
        "val": {
            "rows": len(val.records_by_id), "manifest_sha256": val.manifest_sha256,
            "prediction_sha256": val.manifest["prediction_sha256"],
            "status": val.manifest["status"], "declared_source": val.manifest["prediction_source"],
            "source_order_matches": val.source_order_matches,
        },
    }
    return config, train, val, val_manifest, provenance
