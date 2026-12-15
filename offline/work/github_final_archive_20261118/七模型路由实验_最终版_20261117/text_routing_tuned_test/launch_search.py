from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

p = Path(sys.argv[1]).resolve()
root = Path(__file__).resolve().parent
plan = json.loads((root / "search_plan.json").read_bytes())
jobs = [(c, seed) for c in plan["candidates"] if c["id"] != "c00" for seed in plan["seeds"]]
def work(job):
    candidate, seed = job
    if candidate["family"] != "text":
        for retry in range(120):
            if (root / "features/provenance.json").is_file():
                break
            time.sleep(1)
        else:
            raise RuntimeError("Feature preparation did not complete")
    target = root / "runs" / candidate["id"]
    target.mkdir(parents=True, exist_ok=True)
    with (target / f"seed_{seed}.log").open("x", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(root / "train_candidate.py"),
                        "--package", str(p), "--seed", str(seed), "--candidate", candidate["id"],
                        "--output", str(target / f"seed_{seed}")],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((target / f"seed_{seed}/run.json").read_bytes())["best_development_validation"]
    print(f"{candidate['id']} seed {seed}: {summary['mean_reward_per_request']:.4f}", flush=True)

with ThreadPoolExecutor(max_workers=6) as pool:
    for _ in pool.map(work, jobs):
        pass

