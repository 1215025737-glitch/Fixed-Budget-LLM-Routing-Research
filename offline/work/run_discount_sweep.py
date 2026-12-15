"""Run a paired discount-factor sweep for the budget-reserve ten-feature DQN."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import subprocess
import sys

from train_and_compare_two_budgets import read


BUDGETS = (200, 300, 400)
GAMMAS = (0.0, 0.90, 0.99)
SEEDS = (0, 1, 2)


def train(archive, output, budget, gamma, seed):
    worker = Path(__file__).with_name("train_and_compare_two_budgets.py")
    name = f"budget_{budget}_gamma_{gamma:.2f}_seed_{seed}"
    folder = output / name
    run_path = folder / "run.json"
    if run_path.is_file():
        config, run = read(folder / "config.json"), read(run_path)
        if (config["budget"], config["dqn"]["gamma"], run["seed"], run["episodes"]) != (budget, gamma, seed, 500):
            raise ValueError(f"Existing run does not match {name}")
        return name

    with (output / f"{name}.log").open("x", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-B", "-u", str(worker), "--worker", str(archive), str(folder),
             str(budget), "10", str(seed), "--gamma", str(gamma)],
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    jobs = list(product(BUDGETS, GAMMAS, SEEDS))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(train, args.archive.resolve(), output, *job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            print(f"{index}/{len(jobs)} complete: {future.result()}", flush=True)


if __name__ == "__main__":
    main()
