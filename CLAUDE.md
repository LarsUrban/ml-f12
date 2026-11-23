# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

ML-F12 predicts the MP2-F12 correlation correction (`e_f12`) from cheap quantum-chemistry quantities (conventional MP2 energy components and low-cost F12 terms) computed by the FermiONs++ program. The starting point is MP2-SF12 (Urban, Thompson, Ochsenfeld, JCP 2021). The goal is a model that is cheaper than SF12 and transferable across basis sets.

Most of the project is still a skeleton. `models.py`, `metrics.py`, `train.py`, `scripts/run_pipeline.py` and `tests/` are empty. Only `src/ml_f12/data.py` has real code.

## Commands

The project uses `uv` (Python 3.12, `uv_build` backend, src layout).

```sh
uv sync                          # install deps + dev group (pytest, ruff, jupyterlab)
uv run pytest                    # run tests
uv run pytest tests/test_x.py::test_name   # single test
uv run ruff check . && uv run ruff format .
uv run ml-f12                    # console entry point (ml_f12:main)
```

Type checking is configured for basedpyright in `standard` mode (`[tool.basedpyright]` in pyproject.toml).

## Data model (`src/ml_f12/data.py`)

- One `pandas.DataFrame` with one row per sample, where a sample is one molecule in one orbital basis set. The pair (molecule, basis) is the key of a row.
- Raw input is one FermiONs++ JSON file per sample in `data/raw/` (named like `nh3__cc-pvdz.json`). `load_fermions_dir` turns each file's top-level keys into the DataFrame's columns.
- Column roles
  - `META_COLUMNS` describe the sample and are never model input.
  - Features are chosen by group with `feature_columns(df, groups)`. `"mp2"` gives `MP2_COLUMNS`, `"f12"` gives `F12_TERM_COLUMNS`, and `"ao"` gives every column with an `ao_` prefix, sorted and discovered dynamically.
  - The target is `TARGET_COLUMN = "e_f12"`, the MP2-F12 correction with the extended Brillouin condition (EF12 in FermiONs++), without the CABS singles term. CABS singles (`e_cabs_singles`) is a feature, not part of the target.
- `split_xy(df, columns)` returns `X, y` as float numpy arrays.
- All energies are in Hartree, stored as signed contributions. Unset values are NaN.
- Train/test splits must be grouped by molecule, so the same molecule never appears in both sets.

## Rules for features

- Every feature is a single number per sample (a pair sum or energy contribution).
- A term is only added if its full evaluation scales formally below O(M^4). Half-contracted intermediates are not features. MP2 energies are exempt because MP2 is computed anyway.
- Constant prefactors may be omitted, but must be treated the same for all samples. Non-constant per-pair weights (e.g. the orbital energy sum in the X term) must be included.
- Two-electron energy features are stored as direct and exchange parts. Identical terms enter only once.
- Frozen-core settings are identical for all features and the target.
- Keep feature groups separate so ablation studies (dropping one group) stay easy.
- Comments with equation numbers (e.g. "Eq. 3.169") refer to Section 3.3 of L. Urban's PhD thesis (LMU Munich, 2026), https://edoc.ub.uni-muenchen.de/36780/. Keep that convention when adding F12 terms.

## Notes

- `data/` is git-ignored, so data files are never committed.
- `notebooks/` holds exploratory Jupyter work (`ipykernel`/`jupyterlab` are in the dev group).
