"""Compare two result directories of the same molecules (e.g. CORE vs ASCF guess).

Reads all JSON files of both runs with load_fermions_dir and reports, per
energy column, the largest absolute difference, plus every molecule whose
HF energy differs by more than a threshold (a sign of a different SCF state).

Example:

    uv run python scripts/compare_runs.py \
        data/runs/qm9_tz_pilot/results data/runs/qm9_tz_pilot_ascf/results
"""

import argparse
import sys
from pathlib import Path

from ml_f12.data import load_fermions_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument(
        "--thresh", type=float, default=1e-6, help="E_h, flag |dE_HF| above this"
    )
    args = parser.parse_args()

    a = load_fermions_dir(args.run_a).set_index("molecule")
    b = load_fermions_dir(args.run_b).set_index("molecule")

    only_a = sorted(set(a.index) - set(b.index))
    only_b = sorted(set(b.index) - set(a.index))
    common = sorted(set(a.index) & set(b.index))
    print(f"molecules: {len(a)} in A, {len(b)} in B, {len(common)} in both")
    if only_a:
        print(f"only in A ({len(only_a)}): {' '.join(only_a)}")
    if only_b:
        print(f"only in B ({len(only_b)}): {' '.join(only_b)}")

    energy_columns = [c for c in a.columns if c.startswith("e_") and c in b.columns]
    diff = (b.loc[common, energy_columns] - a.loc[common, energy_columns]).abs()
    print("\nmax |B - A| per column (E_h):")
    for column in energy_columns:
        print(f"  {column:<22} {diff[column].max():.2e}")

    flagged = diff.index[diff["e_hf"] > args.thresh]
    print(f"\n|dE_HF| > {args.thresh:.0e}: {len(flagged)} molecule(s)")
    for name in flagged:
        print(
            f"  {name}  E_HF(A) = {a.at[name, 'e_hf']:.8f}"
            f"  E_HF(B) = {b.at[name, 'e_hf']:.8f}"
            f"  B - A = {b.at[name, 'e_hf'] - a.at[name, 'e_hf']:+.2e}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
