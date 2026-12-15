"""Check archive contents and optionally compare a frozen test replay."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    entries = json.loads((ROOT / "handoff_manifest.json").read_bytes())["files"]
    for name, reference in entries.items():
        path = ROOT / name
        if sha(path) != reference:
            raise ValueError(f"SHA-256 mismatch: {name}")
    print(f"Verified {len(entries)} archive files.")
    if args.compare:
        base = ROOT / "text_routing_tuned_test"
        names = ("methods.csv", "episodes.csv", "steps.jsonl", "predictions.json", "run.json")
        comparison = {name: sha(base / "recorded_test" / name) == sha(base / "test" / name) for name in names}
        print(json.dumps(comparison, indent=2))
        if not all(comparison[name] for name in ("methods.csv", "episodes.csv", "steps.jsonl")):
            parser.exit(1, "At least one outcome or action trace differs from B's recorded test.\n")

if __name__ == "__main__":
    main()

