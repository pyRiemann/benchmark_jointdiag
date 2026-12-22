"""Stopping criteria of the AJD algorithms, on the benchmark results.

Each replayed run records, at every iterate ``B_k``, the candidate criteria
and ``dist_ref``, the Amari distance to the limit of the run. For every run,
criterion and tolerance, the rule ``criterion <= tol`` stops at the first
iterate below it; its quality is ``dist_ref`` there, and its cost the
iteration. ``Jade-eps`` runs ``jade(eps)`` for real, one row per ``eps``.

    uv run python -m reports.stopping_criteria RESULTS [RESULTS ...]

RESULTS are parquet files of benchopt or folders of them. Writes, in
``outputs/report/``, ``stops.csv`` (one row per run, criterion and
tolerance), ``summary.csv`` and ``jade_eps.csv``.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CRITERIA = ("crit", "step", "step_corrected", "rel_grad", "off_change")
TOLS = tuple(10.0**-e for e in range(2, 17, 2))
RUN = ["dataset_name", "objective_name", "solver_name", "idx_rep"]
# the gradient of Pham's likelihood only vanishes at the limits of the
# algorithms that minimize it
LIKELIHOOD = ("Pham", "qndiag", "qndiag-package")


def load(paths):
    """Results of benchopt in ``paths``, files or folders of them, with the
    ``objective_`` prefix removed from the measured columns."""
    files = []
    for p in map(Path, paths):
        files += sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
    df = pd.concat(map(pd.read_parquet, files), ignore_index=True)
    return df.rename(
        columns=lambda c: (
            c if c == "objective_name" else c.removeprefix("objective_")
        )
    )


def _algo(solver, objective):
    """qndiag solves both problems: its orthogonal runs get their label."""
    ortho = "ortho=True" in objective
    return f"{solver} ortho" if ortho and solver == "qndiag" else solver


def stops(df, tols=TOLS):
    """Where the rule ``criterion <= tol`` stops each replayed run.

    Parameters
    ----------
    df : DataFrame
        One row per iterate, as load() returns them.
    tols : tuple of float
        Tolerances.

    Returns
    -------
    st : DataFrame
        One row per run, criterion and tolerance: ``k_stop``, the first
        iteration whose criterion is below ``tol``, and ``err_stop``, its
        ``dist_ref``, both NaN if the run never goes below.
    """
    df = df[~df["solver_name"].str.startswith("Jade-eps")]
    rows = []
    for (dataset, objective, solver, rep), run in df.groupby(RUN):
        run = run.sort_values("stop_val")
        k = run["stop_val"].to_numpy(float)
        err = run["dist_ref"].to_numpy(float)
        common = {
            "dataset": dataset,
            "family": dataset.split("[")[0],
            "algo": _algo(solver, objective),
            "rep": rep,
            "ref_iter": run["ref_iter"].iloc[0],
            "ref_converged": bool(run["ref_converged"].iloc[0]),
        }
        for crit in CRITERIA:
            if crit not in run or run[crit].isna().all():
                continue
            if crit == "rel_grad" and common["algo"] not in LIKELIHOOD:
                continue
            c = run[crit].to_numpy(float)
            for tol in tols:
                below = np.flatnonzero(c <= tol)
                i = below[0] if len(below) else None
                rows.append(
                    common
                    | {
                        "crit": crit,
                        "tol": tol,
                        "k_stop": np.nan if i is None else k[i],
                        "err_stop": np.nan if i is None else err[i],
                    }
                )
    return pd.DataFrame(rows)


def summarize(st):
    """Per algorithm, criterion and tolerance, over the runs: the share that
    never stop, and the error and the iteration at the stop of the others."""

    def one(g):
        stopped = g.dropna(subset=["k_stop"])
        err = stopped["err_stop"]
        return pd.Series(
            {
                "runs": len(g),
                "never_pct": 100 * g["k_stop"].isna().mean(),
                "err_stop_median": err.median(),
                "err_stop_95": err.quantile(0.95),
                "err_stop_max": err.max(),
                "k_stop_median": stopped["k_stop"].median(),
                "k_stop_max": stopped["k_stop"].max(),
            }
        )

    return st.groupby(["algo", "crit", "tol"]).apply(one, include_groups=False)


def jade_eps_table(df):
    """Per ``eps`` of Jade-eps, over the datasets: the Amari distance of
    ``jade(eps)`` to the limit of ``jade(0)``, and its sweeps."""
    runs = df[df["solver_name"].str.startswith("Jade-eps")].copy()
    runs["eps"] = (
        runs["solver_name"].str.extract(r"eps=([^\],]+)")[0].astype(float)
    )
    return (
        runs.groupby("eps")
        .agg(
            runs=("dist_ref", "size"),
            dist_ref_median=("dist_ref", "median"),
            dist_ref_max=("dist_ref", "max"),
            n_iter_median=("n_iter", "median"),
            n_iter_max=("n_iter", "max"),
        )
        .reset_index()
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
    print(f"{len(st)} stops written in {out}")


if __name__ == "__main__":
    main()
