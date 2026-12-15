"""Collect first attempts once. All money values in the SQLite ledger are micro-yuan."""
import argparse
import hashlib
import json
import sqlite3
import time
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
BASE = "https://api.siliconflow.cn/v1"
# Short-context non-cached CNY per million input/output tokens (2026-11-21 reference).
RATES = {"Qwen/Qwen3-8B": ("0","0"),
         "Qwen/Qwen3.5-35B-A3B": ("0.4","3.2"),
         "zai-org/GLM-4.5-Air": ("1","6"),
         "deepseek-ai/DeepSeek-V3.2": ("4","6")}
# Separate cohort so the original four-model reports remain reproducible.
PREMIUM_RATES = {"deepseek-ai/DeepSeek-V4-Pro": ("12","24"),
                 "zai-org/GLM-5.3": ("8","28"),
                 "Pro/moonshotai/Kimi-K2.6": ("6.5","27")}
# Short-context, uncached rates. Use the higher V4.1-Flash time band for estimates.
VALUE_RATES = {"Qwen/Qwen3.5-27B": ("0.6", "4.8"),
               "deepseek-ai/DeepSeek-V4.1-Flash": ("2", "8"),
               "zai-org/GLM-5.3-Flash": ("0.8", "2.8")}
FREE_CANDIDATES = ("Qwen/Qwen3.5-4B", "Qwen/Qwen2.5-7B-Instruct", "XingChenAGI/Xing4.0-29B")
# Short-context input/output prices from SiliconFlow's official pricing table.
QWEN_RATES = {
    "Qwen/Qwen3.5-4B": ("0", "0"),
    "Qwen/Qwen3.5-9B": ("0.5", "4"),
    "Qwen/Qwen3.5-27B": VALUE_RATES["Qwen/Qwen3.5-27B"],
    "Qwen/Qwen3.5-35B-A3B": RATES["Qwen/Qwen3.5-35B-A3B"],
    "Qwen/Qwen3-14B": ("0.5", "2"),
    "Qwen/Qwen3-32B": ("1", "4"),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": ("0.7", "2.8"),
}
QWEN_EXPERIMENT_RATES = {m: rates for m, rates in QWEN_RATES.items() if m != "Qwen/Qwen3.5-4B"}
ALL_RATES = {**RATES, **PREMIUM_RATES, **VALUE_RATES,
             **dict.fromkeys(FREE_CANDIDATES, ("0", "0")), **QWEN_RATES}
DEVELOPMENT_FREE = "XingChenAGI/Xing4.0-29B"
DEVELOPMENT_RATES = {DEVELOPMENT_FREE: ALL_RATES[DEVELOPMENT_FREE],
                     **{m: rates for m, rates in RATES.items() if m != "Qwen/Qwen3-8B"},
                     **VALUE_RATES}
SYSTEM = "Select the single correct option. Reply only with its capital letter."
# Cumulative project ceilings. The remaining 1 yuan stays outside the collector.
CAP = {"smoke":500000,"pilot":1500000,"train":6500000,"val":8000000}
def cost(model, inp, out):
    a,b = map(Decimal,ALL_RATES[model])
    return int((inp*a + out*b).to_integral_value(rounding=ROUND_CEILING))

def collect(db, session, q, model, split, live):
    payload = dict(model=model, messages=[dict(role="system",content=SYSTEM),
                   dict(role="user",content=q["question"])], max_tokens=16, stream=False, temperature=0)
    payload["enable_thinking"] = False
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    # Budget estimate covers short inputs and a buffer for unverified backend tokenization.
    reserve = cost(model, 4096, 8192)
    if not live:
        return
    db.execute("BEGIN IMMEDIATE")
    prior = db.execute("SELECT digest,status FROM calls WHERE id=? AND model=?", (q["id"], model)).fetchone()
    if prior:
        db.rollback()
        if prior[0] != digest or prior[1] not in ("ok","limited"):
            raise SystemExit("Changed or unresolved attempt. Inspect ledger before continuing.")
        return
    used, uncertain = db.execute("SELECT coalesce(sum(held),0), count(CASE WHEN status NOT IN ('ok','limited') THEN 1 END) FROM calls").fetchone()
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiment_v2'").fetchone():
        used += db.execute("SELECT coalesce(sum(micro),0) FROM experiment_v2").fetchone()[0]
    if uncertain or used+reserve > CAP[split]:
        db.rollback()
        raise SystemExit("Paused at budget limit or unresolved attempt; cached data retained.")
    db.execute("INSERT INTO calls VALUES(?,?,?,?,?,?,?,NULL,NULL,NULL)",
               (q["id"],model,split,digest,"pending",reserve,time.time()))
    db.commit()
    start = time.monotonic()
    # No retries, redirects, or logging of authorization headers.
    r = session.post(BASE+"/chat/completions", json=payload, timeout=(10,90),allow_redirects=False)
    elapsed = time.monotonic()-start
    state, held = "review", reserve
    try:
        response = r.json()
        if r.status_code == 429 and reserve == 0:
            state = "limited"
        if r.status_code == 200:
            usage = response["usage"]
            inp, out = usage["prompt_tokens"], usage["completion_tokens"]
            if type(inp) is int and type(out) is int and inp >= 0 and out >= 0:
                held = cost(model, inp, out)
                if held <= reserve and inp <= 4096 and out <= 8192 and isinstance(response["choices"][0]["message"]["content"], str):
                    state = "ok"
    except (ValueError, KeyError, TypeError, IndexError):
        pass
    db.execute("UPDATE calls SET status=?, held=?, raw=?, latency=?, http_status=? WHERE id=? AND model=?",
               (state,held if state=="ok" else max(reserve,held),r.text,elapsed,r.status_code,q["id"],model))
    db.commit()
    if state not in ("ok","limited"):
        raise SystemExit(f"Paused on {model}, HTTP {r.status_code}; record retained.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=list(CAP))
    p.add_argument("--live",action="store_true")
    args = p.parse_args()
    source = ROOT/"data"/(args.split+".jsonl")
    raw = source.read_bytes()
    expected = json.loads((ROOT/"data/manifest.json").read_bytes())["splits"][args.split]
    assert hashlib.sha256(raw).hexdigest() == expected["sha256"]
    rows = [json.loads(s) for s in raw.splitlines()]
    print(f"{args.split}: {len(rows)} questions x {len(RATES)} models.",flush=True)
    if not args.live:
        return
    if args.split != "smoke":
        raise SystemExit("Development collection uses the calibrated pilot.py protocol.")
    key = (ROOT/"api_key.txt").read_text(encoding="utf-8-sig").strip()
    if not key or len(key.split()) != 1:
        raise SystemExit("Please save one API key in api_key.txt.")
    session = requests.Session()
    session.headers["Authorization"] = "Bearer " + key
    res = session.get(BASE+"/models",params={"sub_type":"chat"},timeout=30,allow_redirects=False)
    if res.status_code != 200:
        raise SystemExit(f"Account model list unavailable (HTTP {res.status_code}).")
    missing = set(RATES)-{m["id"] for m in res.json()["data"]}
    if missing:
        raise SystemExit(f"Unavailable candidates: {sorted(missing)}")
    with sqlite3.connect(ROOT/"private/calls.sqlite", timeout=10) as db:
        db.execute("CREATE TABLE IF NOT EXISTS calls(id INTEGER,model TEXT,split TEXT,digest TEXT,status TEXT,held INTEGER,started REAL,raw TEXT,latency REAL,http_status INTEGER,PRIMARY KEY(id,model))")
        db.execute("UPDATE calls SET status='limited' WHERE status='review' AND http_status=429 AND held=0")
        db.commit()
        for row in rows:
            for model in RATES:
                if model == "Qwen/Qwen3-8B" and not db.execute("SELECT 1 FROM calls WHERE id=? AND model=?", (row["id"],model)).fetchone():
                    last = db.execute("SELECT max(started) FROM calls WHERE model=?", (model,)).fetchone()[0]
                    if last:
                        time.sleep(max(0, last + 32 - time.time()))
                collect(db, session, row, model, args.split, True)
        print("Ledger (CNY at reference rates):", db.execute("SELECT SUM(held)/1000000.0 FROM calls").fetchone()[0])

if __name__ == "__main__":
    main()
