"""Stopping criteria of the AJD algorithms, on the benchmark results.

Each replayed run records, at every iterate ``B_k``, the candidate criteria
and ``dist_ref``, the Amari distance to the limit of the run. For every run,
criterion and tolerance, the rule ``criterion <= tol`` stops at the first
iterate below it; its quality is ``dist_ref`` there, and its cost the
iteration. ``Jade-eps`` runs ``jade(eps)`` for real, one row per ``eps``.

    uv run python -m reports.stopping_criteria RESULTS [RESULTS ...]

RESULTS are parquet files of benchopt or folders of them. Writes, in
``outputs/report/``, ``stops.csv`` (one row per run, criterion and
tolerance), ``summary.csv``, ``jade_eps.csv`` and ``references.csv``.
"""

import argparse
from pathlib import Path

import pandas as pd

from benchmark_utils.stopping import (
    jade_eps_table,
    reference_table,
    results_frame,
    stops,
    summarize,
)


def load(paths):
    """Results of benchopt in ``paths``, files or folders of them, as
    ``results_frame`` returns them."""
    files = []
    for p in map(Path, paths):
        files += sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
    return results_frame(
        pd.concat(map(pd.read_parquet, files), ignore_index=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", nargs="+")
    parser.add_argument("--out", default="outputs/report")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(args.results)
    st = stops(df)
    st.to_csv(out / "stops.csv", index=False)
    summarize(st).to_csv(out / "summary.csv")
    jade_eps_table(df).to_csv(out / "jade_eps.csv", index=False)
    reference_table(df).to_csv(out / "references.csv", index=False)
    print(f"{len(st)} stops written in {out}")


if __name__ == "__main__":
    main()
