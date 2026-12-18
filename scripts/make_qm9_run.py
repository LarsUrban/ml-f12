"""Build a self-contained run directory for chained SLURM job arrays on the cluster.

Selects clean QM9 geometries by heavy-atom count and writes

    data/runs/<run_name>/
        joblist.txt        one molecule name per line, sorted by heavy-atom count
        submit_array.sh    one array task = one molecule (line OFFSET + task id)
        run_driver.sh      feeds chunks of <= 1000 tasks to SLURM, max 2 arrays queued
        inputs/<name>.in   from inputs/templates/mp2f12_cc-pvtz-f12.in
        geometries/<name>.xyz
        results/           filled by the jobs
        logs/              filled by SLURM

READ_XYZ in the inputs points to <cluster_root>/<run_name>/geometries/,
so copy the run directory exactly there, e.g.

    rsync -a data/runs/<run_name> lurban@10.0.101.2:<cluster_root>/

and start it on the cluster (login node, survives logout) with

    cd <cluster_root>/<run_name> && nohup bash run_driver.sh >> driver.log 2>&1 &

Examples:

    uv run python scripts/make_qm9_run.py qm9_tz_pilot --max-heavy 6
    uv run python scripts/make_qm9_run.py qm9_tz_h7-9 --min-heavy 7
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "geometries" / "qm9" / "clean"
RUNS_DIR = ROOT / "data" / "runs"
TEMPLATES = ROOT / "inputs" / "templates"
INPUT_TEMPLATE = TEMPLATES / "mp2f12_cc-pvtz-f12.in"

DEFAULT_CLUSTER_ROOT = "/work/lurban/ml-f12/runs"
MAX_ARRAY_TASKS = 1000  # cluster MaxArraySize = 1001 (indices 0..1000)


def heavy_atom_count(xyz_path: Path) -> int:
    """Number of non-hydrogen atoms in a standard XYZ file."""
    lines = xyz_path.read_text().splitlines()[2:]
    return sum(1 for line in lines if line.split() and line.split()[0] != "H")


def fill(template: str, **values: object) -> str:
    """Replace @KEY@ placeholders in a template."""
    for key, value in values.items():
        template = template.replace(f"@{key}@", str(value))
    return template


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_name")
    parser.add_argument("--min-heavy", type=int, default=1)
    parser.add_argument("--max-heavy", type=int, default=9)
    parser.add_argument(
        "--throttle", type=int, default=50, help="max running tasks (user limit: 50)"
    )
    parser.add_argument("--chunk", type=int, default=MAX_ARRAY_TASKS)
    parser.add_argument("--cluster-root", default=DEFAULT_CLUSTER_ROOT)
    args = parser.parse_args()

    if not 1 <= args.chunk <= MAX_ARRAY_TASKS:
        print(f"ERROR: --chunk must be between 1 and {MAX_ARRAY_TASKS}")
        return 1

    selected: list[tuple[int, str]] = []
    for path in sorted(CLEAN_DIR.glob("qm9_*.xyz")):
        n_heavy = heavy_atom_count(path)
        if args.min_heavy <= n_heavy <= args.max_heavy:
            selected.append((n_heavy, path.stem))
    selected.sort()  # small molecules first
    names = [name for _, name in selected]
    if not names:
        print("ERROR: no molecules selected")
        return 1

    run_dir = RUNS_DIR / args.run_name
    if run_dir.exists():
        print(f"ERROR: {run_dir} already exists, refusing to overwrite")
        return 1
    for sub in ("inputs", "geometries", "results", "logs"):
        (run_dir / sub).mkdir(parents=True)

    cluster_run_dir = f"{args.cluster_root}/{args.run_name}"
    input_template = INPUT_TEMPLATE.read_text()
    for name in names:
        shutil.copy(CLEAN_DIR / f"{name}.xyz", run_dir / "geometries")
        text = fill(
            input_template,
            NAME=name,
            XYZ=f"{cluster_run_dir}/geometries/{name}.xyz",
        )
        (run_dir / "inputs" / f"{name}.in").write_text(text)

    (run_dir / "joblist.txt").write_text("\n".join(names) + "\n")

    for script in ("submit_array.sh", "run_driver.sh"):
        text = fill(
            (TEMPLATES / script).read_text(),
            JOBNAME=args.run_name,
            CHUNK=args.chunk,
            THROTTLE=args.throttle,
        )
        (run_dir / script).write_text(text)
        (run_dir / script).chmod(0o755)

    n_chunks = -(-len(names) // args.chunk)  # ceiling division
    print(f"{len(names)} molecules, heavy atoms {args.min_heavy}-{args.max_heavy}")
    print(f"{n_chunks} array(s) of at most {args.chunk} tasks")
    print(f"run directory: {run_dir}")
    print(f"copy to:       {cluster_run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
