"""Restore the frozen online input files from the official MMLU-Pro test parquet."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
QUESTION_SLOT = re.compile(rb'("question"\s*:\s*)null(?=\s*[,}])')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def render(row):
    options = [option.strip() for option in row["options"] if option and option.strip() != "N/A"]
    rendered = "\n".join(f"{chr(65 + number)}. {option}" for number, option in enumerate(options))
    return row["question"].strip() + "\n" + rendered


def restore(source):
    assets = ROOT / "local_inputs"
    manifest = json.loads((assets / "manifest.json").read_bytes())
    raw = source.read_bytes()
    if sha256(raw) != manifest["source_sha256"]:
        raise ValueError("Parquet SHA-256 differs from the frozen official test snapshot.")
    table = pq.read_table(io.BytesIO(raw), columns=["question_id", "question", "options"])
    questions = {row["question_id"]: render(row) for row in table.to_pylist()}
    files = {}
    with ZipFile(assets / "records.zip") as archive:
        if set(archive.namelist()) != manifest["inputs"].keys():
            raise ValueError("Restoration archive and manifest have different input lists.")
        for name, expected in manifest["inputs"].items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT) or path.suffix != ".jsonl":
                raise ValueError(f"Invalid restoration path: {name}")
            restored = []
            for line in archive.read(name).splitlines(keepends=True):
                row = json.loads(line)
                escaped = json.dumps(questions[row["id"]], ensure_ascii=False).encode("utf-8")
                line, count = QUESTION_SLOT.subn(lambda match: match[1] + escaped, line)
                if count != 1 or row["question"] is not None:
                    raise ValueError(f"Expected one question slot per record: {name}")
                restored.append(line)
            data = b"".join(restored)
            if sha256(data) != expected:
                raise ValueError(f"Restored bytes differ from the experiment: {name}")
            if path.exists() and path.read_bytes() != data:
                raise FileExistsError(f"Existing file differs: {name}")
            files[path] = data
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
    print(f"Restored and verified {len(files)} online input files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-parquet", required=True, type=Path)
    restore(parser.parse_args().source_parquet)
