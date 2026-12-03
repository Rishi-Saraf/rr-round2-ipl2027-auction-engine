"""Check that the organisers' data pack in inputs/data_pack/ is the exact copy used for the submitted figures.

The data pack (ball-by-ball, matches, players, teams and related files) belongs to the competition organisers and is not
published in this repository. Copy its seven CSV files into inputs/data_pack/ with their original names, then run:

    python3 check_data_pack.py

Each file is compared with inputs/data_pack_manifest.json by size, line count and SHA-256 hash. Exit code 0 means all
seven files match.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACK = ROOT / "inputs" / "data_pack"
MANIFEST = json.load(open(ROOT / "inputs" / "data_pack_manifest.json"))

fails = 0
print(f"{'File':40} {'Size':>6} {'Lines':>6} {'SHA-256':>8}")
for name, ref in MANIFEST.items():
    f = PACK / name
    if not f.exists():
        print(f"{name:40} MISSING")
        fails += 1
        continue
    h = hashlib.sha256()
    lines = 0
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            lines += chunk.count(b"\n")
    res = ["PASS" if ok else "FAIL" for ok in (f.stat().st_size == ref["bytes"], lines == ref["lines"],
                                               h.hexdigest() == ref["sha256"])]
    fails += res.count("FAIL") > 0
    print(f"{name:40} {res[0]:>6} {res[1]:>6} {res[2]:>8}")
print("All files match." if not fails else f"{fails} file(s) missing or different.")
sys.exit(1 if fails else 0)
