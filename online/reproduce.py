"""Check the handoff or reproduce the two rankings from the stored weights."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
BASE = Path("outputs/online_expanded_4000")


def read(path):
    return json.loads(path.read_bytes())


def check_files():
    lines = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, filename = line.split("  ", 1)
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(filename)
    print(f"SHA256 OK: {len(lines)} files", flush=True)


def smoke():
    for name, budget in (("six_token", 7500), ("three_cny", 5853)):
        path = ROOT / BASE
        folder = path / "experiments" / name / "test"
        if name == "six_token":
            trace = read(path / "six_text_followup/test_traces.json")["0"]
            unit = "tokens_charged"
        else:
            trace = read(folder / "evaluation_traces.json")["methods"]["text_rule_guided_dqn"]["0"]
            unit = "cost_micro"
        data = path / "results" / name
        models = read(data / "manifest.json")["models"]
        rows = (data / "test.jsonl").read_bytes().splitlines()
        total = spent = 0
        for row, event in zip(rows[:50], trace[:50], strict=True):
            question = json.loads(row)
            action = event["action"]
            if event["id"] != question["id"] or not 0 <= action <= len(models):
                raise ValueError("Invalid question or action")
            cost = reward = 0
            if action < len(models):
                answer = question["responses"][models[action]]
                reward = answer["correct"]
                cost = (answer["usage"]["total_tokens"] if name == "six_token"
                        else answer["estimated_micro_cny"])
            spent += cost
            total += reward
            if reward != event["reward"] or cost != event[unit] or spent > budget:
                raise ValueError("First episode differs from the recorded ledger")
        print(f"{name} seed 0, first episode: {total}/50, spent {spent}/{budget}", flush=True)


def contrast(path, group):
    import numpy as np
    traces = read(path / "experiments" / group / "test/evaluation_traces.json")["methods"]
    if group == "six_token":
        trial = read(path / "six_text_followup/test_traces.json")
        control = traces["dqn_3_features"]
    else:
        trial, control = traces["text_rule_guided_dqn"], traces["text_token_rule"]
    gains = []
    for seed, trace in trial.items():
        other = control[seed] if seed in control else control["0"]
        gains.append([a["reward"] - b["reward"] for a, b in zip(trace, other, strict=True)])
    per_episode = np.array(gains).reshape(3, 20, 50).mean(axis=0).sum(axis=1) * 2
    samples = np.random.default_rng(2026).choice(per_episode, (20000, 20)).mean(axis=1)
    print(group, "gain in percentage points", per_episode.mean(), "95% CI",
          np.percentile(samples, [2.5, 97.5]))


def replay():
    # Run in a fresh directory to keep the packaged predictions, hashes and traces intact.
    with tempfile.TemporaryDirectory(prefix="run-", dir=ROOT.parent) as tmp:
        work = Path(tmp) / "run"
        shutil.copytree(ROOT, work)
        start = perf_counter()
        for script, argument in (("evaluate.py", "six_token"), ("evaluate.py", "three_cny"),
                                 ("tune_six_text.py", "test")):
            subprocess.run([sys.executable, "-B", "-X", "utf8", str(BASE / script), argument],
                           cwd=work, check=True)
        for name in ("six_token", "three_cny"):
            for split in ("validation", "test"):
                folder = BASE / "experiments" / name / split
                for file in ("summary.json", "evaluation_traces.json"):
                    before = read(ROOT / folder / file)
                    after = read(work / folder / file)
                    if file == "summary.json":
                        before.pop("freeze_sha256")
                        after.pop("freeze_sha256")
                    if before != after:
                        raise ValueError(f"Mismatch: {folder / file}")
        for file in ("results.json", "val_traces.json", "test_traces.json"):
            rel = BASE / "six_text_followup" / file
            if read(ROOT / rel) != read(work / rel):
                raise ValueError(f"Mismatch: {rel}")
        for group in ("six_token", "three_cny"):
            contrast(work / BASE, group)
        print(f"Full replay OK in {perf_counter()-start:.1f}s. All traces and summaries match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "replay"), default="smoke", nargs="?")
    args = parser.parse_args()
    check_files()
    smoke()
    if args.mode == "replay":
        replay()
