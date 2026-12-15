"""Verify the distributed files using only the Python standard library."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
files = (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
for line in files:
    expected, name = line.split("  ", 1)
    with (root / name).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")
print(f"Verified {len(files)} handoff files")
