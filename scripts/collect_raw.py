"""Copy the FermiONs++ JSON results of the QM9 cluster runs into one folder.

The run directories in data/runs/<run>/results/ are the rsync targets for the
cluster and stay unchanged. This script copies only the JSON files of the runs
listed in RUNS into data/raw/qm9/, which is the single input folder for
load_fermions_dir. Files that already exist there with the same size are
skipped, so the script can simply be rerun after every rsync.

Run from the project root:

    .venv/bin/python scripts/collect_raw.py
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "data" / "runs"
TARGET = ROOT / "data" / "raw" / "qm9"

# Runs whose results are used. All with identical settings (INIGUESS ASCF).
# qm9_tz_pilot (INIGUESS CORE) is deliberately excluded: 16 silent wrong states.
RUNS = ["qm9_tz_pilot_ascf", "qm9_tz_h7-9"]


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    seen: dict[str, str] = {}
    for run in RUNS:
        results = RUNS_DIR / run / "results"
        if not results.is_dir():
            print(f"ERROR: {results} not found")
            return 1
        for src in sorted(results.glob("*.json")):
            if src.name in seen:
                print(f"ERROR: {src.name} in both {seen[src.name]} and {run}")
                return 1
            seen[src.name] = run
            dst = TARGET / src.name
            if dst.exists() and dst.stat().st_size == src.stat().st_size:
                skipped += 1
                continue
            shutil.copy2(src, dst)
            copied += 1
    total = len(list(TARGET.glob("*.json")))
    print(f"copied {copied}, already present {skipped}, total in {TARGET}: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
