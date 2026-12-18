"""Write all characterized QM9 geometries as standard XYZ files.

Input:  data/geometries/qm9/xyz/dsgdb9nsd_XXXXXX.xyz  (original QM9 files)
        data/geometries/qm9/uncharacterized.txt       (molecules to skip)
Output: data/geometries/qm9/clean/qm9_XXXXXX.xyz

The original files are never modified. Problems are collected and
reported at the end; the exit code is 1 if any occurred.
"""

import sys
from pathlib import Path

from ml_f12.qm9 import read_qm9_xyz, read_uncharacterized, write_xyz

QM9_DIR = Path(__file__).resolve().parents[1] / "data" / "geometries" / "qm9"
N_QM9 = 133_885
N_UNCHARACTERIZED = 3_054


def main() -> int:
    source_dir = QM9_DIR / "xyz"
    target_dir = QM9_DIR / "clean"
    target_dir.mkdir(exist_ok=True)

    problems: list[str] = []

    excluded = read_uncharacterized(QM9_DIR / "uncharacterized.txt")
    if len(excluded) != N_UNCHARACTERIZED:
        problems.append(
            f"uncharacterized.txt: {len(excluded)} indices, expected {N_UNCHARACTERIZED}"
        )

    source_files = sorted(source_dir.glob("dsgdb9nsd_*.xyz"))
    if len(source_files) != N_QM9:
        problems.append(f"{len(source_files)} source files, expected {N_QM9}")

    n_written = 0
    n_skipped = 0
    for path in source_files:
        index = int(path.stem.split("_")[1])
        if index in excluded:
            n_skipped += 1
            continue
        try:
            geometry = read_qm9_xyz(path)
            write_xyz(geometry, target_dir / f"qm9_{index:06d}.xyz")
            n_written += 1
        except (ValueError, IndexError) as error:
            problems.append(f"{path.name}: {error}")

    print(f"written: {n_written}, skipped (uncharacterized): {n_skipped}")
    print(f"output:  {target_dir}")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("no problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
