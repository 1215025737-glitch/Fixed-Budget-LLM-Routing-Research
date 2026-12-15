"""Versioned SiliconFlow pilot. Only first attempts enter evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

import requests
from collect import BASE, CAP, RATES, ROOT, cost

CAPS = {"calibration": 500000, "pilot": 1500000, "train": 6500000, "val": 8000000}
PROMPT = "Answer the multiple choice question. Return only a JSON object with the single key answer, whose value is the uppercase option letter. No explanation."
LOCK = threading.Lock()

class SpendingLimitReached(RuntimeError):
    pass

def questions(split):
    name = "smoke" if split == "calibration" else split
    raw = (ROOT/"data"/(name+".jsonl")).read_bytes()
    index = json.loads((ROOT/"data/manifest.json").read_bytes())
    if hashlib.sha256(raw).hexdigest()!=index["splits"][name]["sha256"]:
        raise ValueError("Question manifest mismatch")
    return [json.loads(s) for s in raw.splitlines()]

def payload(q,m):
    letters = list("ABCDEFGHIJ"[:q["options"]])
    request = {"model": m, "messages": [{"role":"system","content":PROMPT},
            {"role":"user","content":q["question"]+'\nReturn only {"answer":"<letter>"}.'}],
            "max_tokens":48, "temperature":0, "enable_thinking":False, "stream":False,
            "response_format":{"type":"json_object"}}
    if m in ("zai-org/GLM-4.5-Air", "zai-org/GLM-5.3", "Pro/moonshotai/Kimi-K2.6"):
        del request["response_format"]
    return request

def parse(raw, q):
    try:
        content=json.loads(raw)["choices"][0]["message"]["content"]
        result=json.loads(content)
        letter=result["answer"]
        if set(result)=={"answer"} and letter in list("ABCDEFGHIJ"[:q["options"]]):
            return letter
    except (ValueError,KeyError,TypeError,IndexError):
        pass
    return ""

def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS experiment_v2(
        stage TEXT, qid INTEGER, model TEXT, digest TEXT, trace TEXT,
        status TEXT, micro INTEGER, started REAL, elapsed REAL, http INTEGER,
        raw TEXT, headers TEXT, PRIMARY KEY(stage,qid,model))""")
    db.commit()

def reserve(db,stage,q,m,body,ceiling=None):
    digest=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    bound=cost(m,4096,8192)
    with LOCK:
        db.execute("BEGIN IMMEDIATE")
        old=db.execute("SELECT digest,status FROM experiment_v2 WHERE stage=? AND qid=? AND model=?",(stage,q["id"],m)).fetchone()
        if old:
            db.rollback()
            if old[0]!=digest:
                raise RuntimeError("Existing attempt has another protocol.")
            return None
        used=db.execute("SELECT coalesce(sum(held),0) FROM calls").fetchone()[0]
        used+=db.execute("SELECT coalesce(sum(micro),0) FROM experiment_v2").fetchone()[0]
        if bound and used+bound>(CAPS[stage] if ceiling is None else ceiling):
            db.rollback()
            raise SpendingLimitReached("Phase spending limit reached")
        trace=uuid4().hex
        db.execute("INSERT INTO experiment_v2 VALUES (?,?,?,?,?,?,?,?,NULL,NULL,NULL,NULL)",
                   (stage,q["id"],m,digest,trace,"pending",bound,time.time()))
        db.commit()
        return trace,bound

def worker(stage,rows,model,key,ceiling=None,initial_gap=0.1,stop_on_rate_limit=False):
    with requests.Session() as session, sqlite3.connect(ROOT/"private/calls.sqlite",timeout=15) as db:
        session.headers.update({"Authorization":"Bearer "+key})
        gap=initial_gap
        for q in rows:
            body=payload(q,model)
            reservation=reserve(db,stage,q,model,body,ceiling)
            if reservation is None:
                continue
            trace,bound=reservation
            start=time.monotonic()
            try:
                r=session.post(BASE+"/chat/completions",json=body,headers={"X-Trace-Id":trace},
                               allow_redirects=False,timeout=(10,75))
            except requests.RequestException as err:
                # A timeout may already be billable. Preserve the entire reservation and
                # move to the next question without issuing another attempt.
                with LOCK:
                    db.execute("UPDATE experiment_v2 SET status='transport',elapsed=?,raw=? WHERE trace=?",
                               (time.monotonic()-start,json.dumps({"transport_error":type(err).__name__}),trace))
                    db.commit()
                time.sleep(3)
                continue
            h={k:v for k,v in r.headers.items() if any(s in k.lower() for s in ("rate","retry","trace"))}
            state,amount="review",bound
            if r.status_code==429:
                state="limited"
                # Unknown paid fee stays reserved. Free limit costs zero.
                gap=max(gap,32 if cost(model,1,1)==0 else 3)
            elif 500 <= r.status_code < 600:
                state="service_error"
            elif r.status_code==451:
                state="refused"
            elif r.status_code==200:
                u=r.json()["usage"]
                a,b=u["prompt_tokens"],u["completion_tokens"]
                if type(a)==int and type(b)==int and min(a,b)>=0:
                    amount=cost(model,a,b)
                    state="ok" if amount<=bound else "review"
            with LOCK:
                db.execute("""UPDATE experiment_v2 SET status=?,micro=?,elapsed=?,http=?,raw=?,headers=?
                           WHERE trace=?""",(state,amount,time.monotonic()-start,r.status_code,r.text,json.dumps(h),trace))
                db.commit()
            if state=="review":
                raise RuntimeError(f"{model} HTTP {r.status_code}, review required")
            if r.status_code==429:
                if stop_on_rate_limit:
                    return False
                time.sleep(max(60,gap))
            elif state=="service_error":
                time.sleep(10)
            else:
                time.sleep(gap)
        print(stage,model,"complete",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=CAPS)
    p.add_argument("--limit",type=int)
    p.add_argument("--pool",choices=("all","paid","free"),default="all")
    p.add_argument("--only-model",choices=tuple(RATES))
    p.add_argument("--reverse",action="store_true",help="Process missing items from the end of the frozen list.")
    p.add_argument("--live",action="store_true")
    args=p.parse_args()
    rows=questions(args.stage)
    if args.limit:
        rows=rows[:args.limit]
    if args.reverse:
        rows.reverse()
    models=[m for m in RATES if args.pool=="all" or (cost(m,1,1)>0)==(args.pool=="paid")]
    if args.only_model:
        models=[args.only_model]
    if not args.live:
        print("dry run:",args.stage,len(rows)*len(models),"first attempts")
        return
    key=(ROOT/"api_key.txt").read_text(encoding="utf-8-sig").strip()
    with sqlite3.connect(ROOT/"private/calls.sqlite") as db:
        setup(db)
        db.execute("""UPDATE experiment_v2 SET stage='unsupported_json_probe' WHERE stage='calibration'
                   AND model='zai-org/GLM-4.5-Air' AND http=400 AND raw LIKE '%Json mode is not supported%'""")
        db.execute("UPDATE experiment_v2 SET status='service_error' WHERE status='review' AND http BETWEEN 500 AND 599")
        db.execute("UPDATE experiment_v2 SET status='refused' WHERE status='review' AND http=451")
        db.commit()
    with ThreadPoolExecutor(max_workers=len(RATES)) as pool:
        jobs=[pool.submit(worker,args.stage,rows,m,key) for m in models]
        for job in jobs:
            job.result()

if __name__=="__main__":
    main()

