import json
from pathlib import Path
import sys
from hashlib import sha256

package = Path(sys.argv[1])
sys.path[:0] = [str(package), str(package / "runtime"), str(package / "复习依据")]
from run_same_machine import verify_package
from src.text_prediction_inputs import load_delivery
from run_validation import fit_predictors, predict_observable, fit_binary
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib

verify_package()
config, train, val, _, prov = load_delivery(package / "runtime", package / "delivery")
proposal = json.loads((package / "delivery/extension_config.proposed.json").read_bytes())
fold_path = package / "预测溯源补充/folds.json"
assert sha256(fold_path.read_bytes()).hexdigest() == train.manifest["folds_sha256"]
folds = json.loads(fold_path.read_bytes())["folds"]
out = Path("features")
out.mkdir(exist_ok=False)

ids = list(train.records_by_id)
positions = {sid: i for i, sid in enumerate(ids)}
train_rows = list(train.records_by_id.values())
lens = np.asarray([len(row["question"]) for row in train_rows], dtype=float).reshape(-1, 1)
targets = np.asarray([[row["scores"][m] for m in config["models"]] for row in train_rows], dtype=int)
oof = np.full(targets.shape, np.nan)
for fold in folds:
    fit, held = [[positions[sid] for sid in fold[k]] for k in ("fit_sample_ids", "held_out_sample_ids")]
    assert set(fit).isdisjoint(held) and set(fit).union(held) == set(range(len(ids)))
    assert np.isnan(oof[held]).all()
    scale = StandardScaler()
    x_fit, x_held = scale.fit_transform(lens[fit]), scale.transform(lens[held])
    for i in range(7):
        model = fit_binary(x_fit, targets[fit, i], proposal)
        oof[held, i] = model if isinstance(model, float) else model.predict_proba(x_held)[:, 1]
assert np.isfinite(oof).all()
with (out / "train_length.json").open("x", encoding="utf-8") as stream:
    json.dump(dict(zip(ids, oof.tolist(), strict=True)), stream, allow_nan=False)
bundle = fit_predictors(train_rows, proposal)
val_obs = [{k: row[k] for k in ("sample_id", "question")} for row in val.records_by_id.values()]
preds = predict_observable(bundle, val_obs)
joblib.dump(bundle, out / "train_only_predictor.joblib", compress=3)
length = {row["sample_id"]: row["predicted_scores"] for row in preds["length"]}
with (out / "val_length.json").open("x", encoding="utf-8") as stream:
    json.dump(length, stream, allow_nan=False)
rebuilt = np.asarray([row["predicted_scores"] for row in preds["text"]])
delivered = np.asarray(list(val.predictions_by_id.values()))
diff = float(np.max(np.abs(rebuilt - delivered)))
if diff > 1e-6:
    raise ValueError(f"Train-only refit differs from delivered validation text probabilities: {diff}")
report = {"text_refit_max_absolute_validation_difference": diff, "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
          "provenance": prov, "files": {p.name: sha256(p.read_bytes()).hexdigest() for p in out.iterdir()},
          "feature_scope": "Length predictions are OOF on train and fit on full train for val. Blend is a 50/50 mean of text and length."}
(out / "provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(f"TRAIN/VAL features ready; text refit max probability difference {diff:.3g}", flush=True)

