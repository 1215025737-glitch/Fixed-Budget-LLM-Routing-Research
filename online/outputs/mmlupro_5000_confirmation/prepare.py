"""Freeze a balanced 500-question MMLU-Pro collection plan before paid requests."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import random
import re
import sqlite3
import sys
import unicodedata

import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HANDOFF = (ROOT.parent / "MMLUPro-5000-Handoff"
           / "A给B_MMLU-Pro5000新题独立复核交接包_20261207")
SOURCE = ROOT / "siliconflow-live/private/test-source.parquet"
SEED = 20261207
CANDIDATE_LIMIT = 0.45
WITHIN_LIMIT = 0.35
# Manual review of the nearest pairs in the initial candidate draw.
MANUAL_EXCLUSIONS = {186, 410, 812, 1818, 2809, 8970, 10663}
REVIEW_REPLACEMENTS = {189, 350, 4369, 9716}
QUESTION_COUNT = 500
EPISODE_LENGTH = 50


def jsonl(path):
    return (json.loads(line) for line in path.read_bytes().splitlines() if line.strip())


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def fingerprint(value):
    return sha256(normalize(value).encode()).hexdigest()


def matching_text(value):
    text = normalize(value)
    return re.sub(r"^(?:which of the following|what is the following|choose the correct option)\b", "", text)


def old_ids(source_ids):
    deny = list(jsonl(HANDOFF / "prior_question_exclusions.jsonl"))
    official = {row["id"] for row in deny}
    old = set(official)
    for project in ROOT.iterdir():
        if not project.is_dir() or not project.name.startswith(("qwen-", "ladder-", "siliconflow-")):
            continue
        for p in project.rglob("*.jsonl"):
            if p.stem not in {"train", "val", "test", "pilot", "smoke", "reuse", "scores", "response_scores"}:
                continue
            for row in jsonl(p):
                qid = row.get("id", row.get("question_id"))
                if type(qid) is int and qid in source_ids:
                    old.add(qid)
        for path in (project / "private").glob("*.sqlite"):
            connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                for table, column in (("attempts", "qid"), ("experiment_v2", "qid"), ("calls", "id"),
                                      ("response", "qid"), ("replacements", "old_id"), ("replacements", "new_id")):
                    if table in tables:
                        old.update(row[0] for row in connection.execute(f"SELECT DISTINCT {column} FROM {table}")
                                   if row[0] in source_ids)
            finally:
                connection.close()
    return official, old, {row["question_sha256"] for row in deny}


def cost_estimate(rows, policy):
    # Use historical usage from the identical six-model collection protocol.
    source = ROOT / "qwen-six-2000-token-final/data/scored/test.jsonl"
    history = list(jsonl(source))
    length_ratio = ((sum(len(row["question"]) for row in rows) / len(rows) + 160)
                    / (sum(len(row["question"]) for row in history) / len(history) + 160))
    costs = {}
    for model, (input_rate, output_rate) in policy["nominal_rates_in_model_order"].items():
        usage = [row["responses"][model]["usage"] for row in history]
        costs[model] = round(len(rows) / len(history) * sum(item["prompt_tokens"] * length_ratio * float(input_rate)
                                 + item["completion_tokens"] * float(output_rate)
                                 for item in usage if item is not None) / 1_000_000, 6)
    return costs


def main(*, output=HERE, seed=SEED, question_count=QUESTION_COUNT,
         diagnosis=None, review_replacements=REVIEW_REPLACEMENTS):
    data_dir = output / "input"
    if data_dir.exists():
        raise FileExistsError(f"Frozen inputs already exist at {data_dir}")
    source_hash = checksum(SOURCE)
    original = json.loads((ROOT / "siliconflow-live/data/manifest.json").read_bytes())
    if source_hash != original["source_sha256"]:
        raise ValueError("Local source is not the frozen benchmark snapshot")
    supplied = json.loads((HANDOFF / "source_data_reference.json").read_bytes())
    if checksum(HANDOFF / "prior_question_exclusions.jsonl") != supplied["excluded_question_file_sha256"]:
        raise ValueError("A's exclusion file checksum mismatch")
    sys.path.insert(0, str(ROOT / "qwen-six-2000"))
    from prepare_data import render

    columns = ["question_id", "question", "options", "answer_index", "category"]
    source = {row["question_id"]: row for row in pq.read_table(SOURCE, columns=columns).to_pylist()}
    official, previous, exact_full = old_ids(source)
    diagnostic_ids = set()
    diagnostic_sha = None
    if diagnosis is not None:
        original_plan = json.loads((diagnosis.parent / "question_freeze.json").read_bytes())
        diagnostic_sha = checksum(diagnosis)
        if diagnostic_sha != original_plan["question_file_sha256"]:
            raise ValueError("Previous diagnostic split differs from the frozen archive")
        diagnostic_rows = list(jsonl(diagnosis))
        diagnostic_ids = {row["id"] for row in diagnostic_rows}
        if len(diagnostic_ids) != len(diagnostic_rows) or len(diagnostic_rows) != 500:
            raise ValueError("Expected 500 distinct diagnostic questions")
        previous.update(diagnostic_ids)
        exact_full.update(fingerprint(row["question"]) for row in diagnostic_rows)
    exact_stem = {fingerprint(source[qid]["question"]) for qid in previous}
    rendered = {}
    for qid, raw in source.items():
        if qid in previous or qid in MANUAL_EXCLUSIONS or fingerprint(raw["question"]) in exact_stem:
            continue
        result = render(raw)
        if result is not None and fingerprint(result[0]["question"]) not in exact_full:
            row, key = result
            rendered[qid] = dict(row, gold_answer=key)
    before = sorted(previous)
    candidates = sorted(rendered)
    corpus = [matching_text(source[qid]["question"]) for qid in (*before, *candidates)]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    features = vec.fit_transform(corpus).tocsr()
    past, proposed = features[:len(before)], features[len(before):]
    nearest = {}
    for offset in range(0, len(candidates), 128):
        match = (proposed[offset:offset+128] @ past.T).toarray()
        for i, index in enumerate(match.argmax(axis=1)):
            nearest[candidates[offset+i]] = (float(match[i, index]), before[index])
    pos = {qid: i for i, qid in enumerate(candidates)}
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for qid, row in rendered.items():
        if nearest[qid][0] < CANDIDATE_LIMIT:
            buckets[row["category"]].append(qid)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    categories = sorted(buckets)
    picks, queue, selected_stems = [], [], set()
    while len(picks) < question_count:
        if not queue:
            queue = categories.copy()
            if not queue:
                raise ValueError(f"Not enough distinct questions for {question_count} items")
            rng.shuffle(queue)
        category = queue.pop()
        while buckets[category]:
            qid = buckets[category].pop()
            stem = fingerprint(source[qid]["question"])
            if stem in selected_stems:
                continue
            if picks and (proposed[pos[qid]] @ proposed[[pos[prior] for prior in picks]].T).max() >= WITHIN_LIMIT:
                continue
            picks.append(qid)
            selected_stems.add(stem)
            break
        else:
            # Continue round-robin among the other categories once this one runs out.
            categories.remove(category)
    for slot, qid in enumerate(picks):
        if qid not in review_replacements:
            continue
        others = picks[:slot] + picks[slot+1:]
        category = rendered[qid]["category"]
        counts = Counter(rendered[i]["category"] for i in others)
        choices = sorted(buckets, key=lambda name: (name != category, counts[name], name))
        other_features = proposed[[pos[i] for i in others]]
        for name in choices:
            bucket = buckets[name]
            while bucket:
                candidate = bucket.pop()
                stem = fingerprint(source[candidate]["question"])
                if candidate in review_replacements or stem in selected_stems or nearest[candidate][0] >= 0.30:
                    continue
                if (proposed[pos[candidate]] @ other_features.T).max() < 0.25:
                    picks[slot] = candidate
                    selected_stems.add(stem)
                    break
            if picks[slot] != qid:
                break
        else:
            raise ValueError(f"No sufficiently distinct replacement for {qid}")
    rows = [dict(rendered[qid], episode=i // EPISODE_LENGTH) for i, qid in enumerate(picks)]
    assert not set(picks) & previous
    assert len({fingerprint(row["question"]) for row in rows}) == question_count
    episodes = {"episode_length": EPISODE_LENGTH, "episodes": [
        {"episode": i // EPISODE_LENGTH, "question_ids": picks[i:i+EPISODE_LENGTH]}
        for i in range(0, question_count, EPISODE_LENGTH)
    ]}
    data_dir.mkdir(parents=True)
    pool = data_dir / "new_questions.jsonl"
    pool.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n")
    episode_file = data_dir / "episode_manifest.json"
    episode_file.write_text(json.dumps(episodes, indent=2) + "\n", encoding="utf-8", newline="\n")
    top = []
    for qid in sorted(picks, key=nearest.get, reverse=True)[:15]:
        similarity, other = nearest[qid]
        top.append({"id": qid, "compared_to_prior_id": other, "similarity": round(similarity, 4),
                    "new_stem": source[qid]["question"], "prior_stem": source[other]["question"]})
    internal_features = proposed[[pos[qid] for qid in picks]]
    internal = (internal_features @ internal_features.T).tocoo()
    edges = sorted(((v, picks[i], picks[j]) for i, j, v in zip(internal.row, internal.col, internal.data)
                    if i < j), reverse=True)[:10]
    within = [{"id": a, "compared_to_fresh_id": b, "similarity": round(float(v), 4),
               "new_stem": source[a]["question"], "other_stem": source[b]["question"]} for v, a, b in edges]
    (output / "closest_prior_pairs.json").write_text(
        json.dumps({"prior": top, "within": within}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    policy_path = HANDOFF / "frozen_policy/protocol.json"
    rates_estimate = cost_estimate(rows, json.loads(policy_path.read_bytes()))
    manifest = {
        "source": "TIGER-Lab/MMLU-Pro test",
        "source_sha256": source_hash,
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "questions": len(rows),
        "episode_length": EPISODE_LENGTH,
        "categories": dict(sorted(Counter(row["category"] for row in rows).items())),
        "prior_exclusion_sha256": supplied["excluded_question_file_sha256"],
        "prior_exclusion_ids": len(official),
        "extended_exclusion_ids": len(previous),
        "previous_exact_id_overlaps": 0,
        "previous_exact_stem_overlaps": 0,
        "prior_exact_rendered_overlaps": 0,
        "similarity_method": "casefolded stem, character TF-IDF 3-5 grams, cosine",
        "max_allowed_cosine_exclusive": CANDIDATE_LIMIT,
        "max_allowed_new_pair_cosine_exclusive": WITHIN_LIMIT,
        "highest_prior_similarity": max(round(nearest[qid][0], 4) for qid in picks),
        "manually_excluded_ids": sorted(MANUAL_EXCLUSIONS | review_replacements),
        "frozen_policy_sha256": checksum(policy_path),
        "question_file_sha256": checksum(pool),
        "episode_manifest_sha256": checksum(episode_file),
        "planned_api_calls": question_count * len(rates_estimate),
        "estimated_cny_at_frozen_rates": round(sum(rates_estimate.values()), 6),
        "estimated_cny_by_model": rates_estimate,
    }
    if diagnosis is not None:
        exclusions = output / "prior_ids_and_stem_hashes.jsonl"
        exclusions.write_text("".join(json.dumps({
            "id": qid, "source_stem_sha256": fingerprint(source[qid]["question"]),
            "on_A_list": qid in official, "diagnostic_500": qid in diagnostic_ids,
        }) + "\n" for qid in sorted(previous)), encoding="utf-8", newline="\n")
        manifest.update({
            "prior_diagnostic_question_count": len(diagnostic_ids),
            "prior_diagnostic_question_sha256": diagnostic_sha,
            "prior_diagnostic_id_overlaps": len(set(picks) & diagnostic_ids),
            "expanded_exclusion_sha256": checksum(exclusions),
            "offline_budget_per_episode_total_tokens": 5000,
            "soft_budget_pace_lambda": 0.20,
            "scope": "Data collection only for frozen original DQN vs soft budget pacing",
        })
    (data_dir / "question_freeze.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
