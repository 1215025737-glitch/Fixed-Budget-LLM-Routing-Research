import json
from pathlib import Path
import sys
from hashlib import sha256
from shutil import copyfile

package = Path(sys.argv[1])
sys.path[:0] = [str(package), str(package / "runtime"), str(package / "复习依据")]
from run_same_machine import verify_package
from src.text_prediction_inputs import load_delivery
from run_validation import predict_observable
from predictor_io import load_predictor
import numpy as np

verify_package()
config, train, val, _, prov = load_delivery(package / "runtime", package / "delivery")
source = package / "预测溯源补充/predictor_bundle.joblib"
assert sha256(source.read_bytes()).hexdigest() == val.manifest["predictor_bundle_sha256"]
bundle = load_predictor(source)
if bundle["training_rows"] != len(train.records_by_id) or bundle["models"] != config["models"]:
    raise ValueError("Predictor scope or model order differs")
val_obs = [{k: row[k] for k in ("sample_id", "question")} for row in val.records_by_id.values()]
preds = predict_observable(bundle, val_obs)
diff = float(np.max(np.abs(
    np.asarray([row["predicted_scores"] for row in preds["text"]])
    - np.asarray(list(val.predictions_by_id.values()))
)))
assert diff < 1e-10, diff
out = Path("features")
with (out / "val_length.json").open("w", encoding="utf-8") as stream:
    json.dump({row["sample_id"]: row["predicted_scores"] for row in preds["length"]}, stream, allow_nan=False)
copyfile(source, out / "verified_fulltrain.joblib")
report = {"text_validation_max_abs_error": diff, "B_refit_rejected_max_abs_error": 0.03531120653894537,
          "provenance": prov, "files": {name: sha256((out / name).read_bytes()).hexdigest() for name in
          ("train_length.json", "val_length.json", "verified_fulltrain.joblib")},
          "feature_scope": "Length OOF from published folds, frozen A full-train predictor for validation and test."}
tmp = out / "provenance.tmp"
tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
tmp.replace(out / "provenance.json")
print(f"A predictor validation maximum error: {diff:.3g}; features ready", flush=True)

