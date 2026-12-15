"""Extract the archived WinoGrande and ARC-Challenge input from RouterBench."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from profile_routerbench import RestrictedFrameLoader
from replay_hellaswag_policies_cross_task import prompt_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original RouterBench 0-shot pickle from the dataset repository")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with ZipFile(root / "outputs/RouterBench_跨任务复核结果.zip") as original:
        protocol = json.loads(original.read("frozen_protocol.json"))
    with args.source.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != protocol["source_file_sha256"]:
            raise ValueError("The RouterBench source differs from the frozen snapshot")
        source.seek(0)
        frame = RestrictedFrameLoader(source).load().set_index("sample_id")
    destination = root / "data/routerbench_cross_task_frozen.jsonl"
    destination.parent.mkdir(exist_ok=True)
    models = protocol["original_model_order"]
    with destination.open("w", encoding="utf-8", newline="\n") as target:
        for task in protocol["tasks"].values():
            for episode in task["episodes"]:
                for sid in episode["sample_ids"]:
                    raw = frame.loc[sid, ["prompt", *models]]
                    scores = {model: int(raw[model]) for model in models}
                    if any(raw[model] not in (0, 1) for model in models):
                        raise ValueError(f"Invalid score for {sid}")
                    record = {"sample_id": sid, "question": prompt_text(raw["prompt"]), "scores": scores}
                    target.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
