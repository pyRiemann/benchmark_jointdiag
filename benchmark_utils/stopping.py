"""Where candidate stopping criteria stop the replayed runs.

Shared by ``reports/`` and the custom plots of ``plots/``, on the results
of benchopt as ``results_frame`` returns them.
"""

import re

import numpy as np
import pandas as pd

CRITERIA = ("crit", "step", "step_corrected", "rel_grad", "off_change")
TOLS = tuple(10.0**-e for e in range(2, 17, 2))
RUN = ["dataset_name", "objective_name", "solver_name", "idx_rep"]
# the gradient of Pham's likelihood only vanishes at the limits of the
# algorithms that minimize it
LIKELIHOOD = ("Pham", "qndiag", "qndiag-package")


def family(dataset):
    """Family of a dataset: Simulated, or BNCI2014_001 with its use case."""
    name = dataset.split("[")[0]
    kind = re.search(r"kind=(\w+)", dataset)
    return f"{name} {kind[1]}" if kind else name


def algorithms(df):
    """Algorithms of the replayed runs, as ``stops`` labels them."""
    runs = df[~df["solver_name"].str.startswith("Jade-eps")]
    runs = runs.drop_duplicates(["solver_name", "objective_name"])
    return sorted(set(map(_algo, runs["solver_name"], runs["objective_name"])))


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
            "family": family(dataset),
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


def rule_stops(df, solver, crit, tol, n_iter_max):
    """Where a function stopped by ``crit <= tol`` or after ``n_iter_max``
    iterations stops each replayed run of ``solver``.

    Parameters
    ----------
    df : DataFrame
        One row per iterate, as load() returns them.
    solver : str
        Name of the solver.
    crit : str
        Column of the criterion.
    tol : float
        Tolerance.
    n_iter_max : int
        Maximum number of iterations.

    Returns
    -------
    st : DataFrame
        One row per run: ``k_stop``, the first iteration whose criterion is
        below ``tol``, or ``n_iter_max`` when none is, ``capped``, where the
        function warns; ``err_stop``, the ``dist_ref`` there.
    """
    rows = []
    runs = df[df["solver_name"] == solver].groupby(RUN, sort=False)
    for (dataset, _, _, rep), run in runs:
        run = run.sort_values("stop_val")
        k = run["stop_val"].to_numpy(int)
        below = np.flatnonzero((run[crit] <= tol) & (k <= n_iter_max))
        # a record ending at a fixed point before the cap stops there
        last = np.searchsorted(k, n_iter_max, "right") - 1
        i = below[0] if len(below) else last
        rows.append(
            {
                "dataset": dataset,
                "rep": rep,
                "k_stop": k[i],
                "err_stop": run["dist_ref"].iloc[i],
                "capped": not len(below) and k[i] == n_iter_max,
            }
        )
    return pd.DataFrame(rows)


def problem_size(dataset):
    """``(n_matrices, n)`` of a dataset of the benchmark, from its name."""
    if dataset.startswith("BNCI2014_001"):  # 4 classes, 11 cospectra
        return (4, 22) if "kind=csp" in dataset else (11, 22)
    params = dict(re.findall(r"(\w+)=([^,\]]+)", dataset))
    return int(params["n_matrices"]), int(params["n_features"])


def stop_time(st, times, function, code):
    """Time of each stop: the setup and ``k_stop`` iterations of
    ``function``, timed by ``reports/iteration_time.py`` for the size of the
    problem of the run.

    Parameters
    ----------
    st : DataFrame
        Stops, with columns ``dataset`` and ``k_stop``.
    times : DataFrame
        Times of ``reports/iteration_time.py``.
    function : str
        Function of pyRiemann: ``jade``, ``ajd_pham`` or ``uwedge``.
    code : str
        Version of pyRiemann timed: ``current`` or ``proposed``.

    Returns
    -------
    t : ndarray, shape (len(st),)
        Times in seconds.
    """
    t = times[(times["function"] == function) & (times["code"] == code)]
    t = t.set_index(["n_matrices", "n"])
    size = pd.MultiIndex.from_tuples(map(problem_size, st["dataset"]))
    t = t.loc[size]
    return (
        t["setup_s"].to_numpy()
        + st["k_stop"].to_numpy() * t["iteration_s"].to_numpy()
    )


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


def results_frame(df):
    """Results of benchopt with full names and measures without prefix.

    Parameters
    ----------
    df : DataFrame
        Results as ``benchopt.results.read_results`` returns them, or as
        a custom plot receives them (short names, with the full ones in
        ``*_full_name``).

    Returns
    -------
    df : DataFrame
        One row per iterate, the ``objective_`` prefix removed from the
        measured columns, and the names of solvers, datasets and
        objectives with all their parameters.
    """
    df = df.rename(
        columns=lambda c: (
            c
            if c in ("objective_name", "objective_full_name")
            else c.removeprefix("objective_")
        )
    )
    for kind in ("solver", "dataset", "objective"):
        if f"{kind}_full_name" in df:
            df[f"{kind}_name"] = df[f"{kind}_full_name"]
    return df


def reference_table(df):
    """Per algorithm, how the limit of its runs, the reference, was reached:
    runs at a fixed point or stopped by the algorithm, iterations, and the
    largest last step and relative gradient of the other runs."""
    runs = df[~df["solver_name"].str.startswith("Jade-eps")]
    runs = runs.drop_duplicates(RUN).copy()
    runs["algo"] = list(
        map(_algo, runs["solver_name"], runs["objective_name"])
    )
    capped = runs[~runs["ref_converged"].astype(bool)]
    table = runs.groupby("algo").agg(
        runs=("ref_iter", "size"),
        converged=("ref_converged", "sum"),
        iter_median=("ref_iter", "median"),
        iter_max=("ref_iter", "max"),
    )
    last = capped.groupby("algo").agg(
        capped_step_max=("ref_step", "max"),
        capped_rel_grad_max=("ref_rel_grad", "max"),
    )
    return table.join(last).reset_index()
