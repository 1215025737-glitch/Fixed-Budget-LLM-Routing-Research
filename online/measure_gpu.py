"""Repeat the three archived six-model configurations, keeping the archive intact."""

import argparse
from contextlib import redirect_stdout
import csv
import json
from pathlib import Path
import platform
from statistics import mean, stdev
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch


def measure(destination, repeats):
    import torch

    module_path = Path(__file__).resolve().parent / "outputs/online_expanded_4000"
    sys.path.insert(0, str(module_path))
    import tune_six_text as experiment

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for this timing run")
    torch.set_num_threads(1)
    torch.cuda.init()
    destination.mkdir(parents=True, exist_ok=False)
    original_trainer = experiment.gpu_dqn.train_gpu
    timings = []

    def timed_trainer(env, train, validation, config, config_hash, out):
        torch.cuda.synchronize()
        started = perf_counter()
        selected = original_trainer(env, train, validation, config, config_hash, out)
        torch.cuda.synchronize()
        timings.append(dict(round=round_number, config=out.name, seconds=perf_counter() - started,
                            episodes=config["training_episodes_per_seed"], seeds=len(config["dqn_seeds"])))
        return selected

    with (destination / "raw.csv").open("w", encoding="utf-8", newline="") as raw:
        writer = csv.DictWriter(raw, fieldnames=("round", "config", "seconds", "episodes", "seeds"))
        writer.writeheader()
        for round_number in range(1, repeats + 1):
            with TemporaryDirectory(prefix="timing-", dir=destination) as tmp:
                with (destination / f"round-{round_number}.log").open("w", encoding="utf-8") as log:
                    with redirect_stdout(log), patch.object(experiment, "OUT", Path(tmp)):
                        with patch.object(experiment.gpu_dqn, "train_gpu", timed_trainer):
                            experiment.fit()
            rows = [r for r in timings if r["round"] == round_number]
            if {r["config"] for r in rows} != {"shaped", "scaled", "scaled_double"} or len(rows) != 3:
                raise RuntimeError("Expected exactly one training run for each configuration")
            writer.writerows(rows)
            raw.flush()
            print(f"Round {round_number}: {sum(r['seconds'] for r in rows):.2f} s", flush=True)

    totals = [sum(r["seconds"] for r in timings if r["round"] == i) for i in range(1, repeats + 1)]
    summary = dict(device=torch.cuda.get_device_name(0), platform=platform.platform(), python=platform.python_version(),
                   torch=torch.__version__, cuda=torch.version.cuda, repeats=repeats,
                   round_seconds=totals, mean_seconds=mean(totals), sd_seconds=stdev(totals) if repeats > 1 else None)
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 11))
    args = parser.parse_args()
    measure(args.out.resolve(), args.repeats)
