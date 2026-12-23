import numpy as np
import pandas as pd
from benchopt import BasePlot

from benchmark_utils.stopping import (
    RUN,
    _algo,
    algorithms,
    family,
    results_frame,
)

N_POINTS = 60  # iterates per run, log-spaced: the HTML report stays small
CRITERIA = ["crit", "step", "step_corrected", "rel_grad", "off_change"]


class Plot(BasePlot):
    """Amari distance to the limit against a criterion, at each iterate.

    Points above the line error = criterion would stop too early with a
    tolerance equal to the criterion; one colour per family of datasets,
    up to 60 log-spaced iterates per run.
    """

    name = "Error against criterion"
    type = "scatter"
    options = {
        "algorithm": lambda df: algorithms(results_frame(df)),
        "criterion": CRITERIA,
    }

    def _iterates(self, df):
        # thinned once for all the options of the same results
        if getattr(self, "_df", None) is not df:
            self._df, self._it = df, thin(results_frame(df))
        return self._it

    def plot(self, df, algorithm, criterion):
        it = self._iterates(df)
        it = it[it["algo"] == algorithm]
        if criterion not in it or it[criterion].isna().all():
            return []
        it = it[(it[criterion] > 0) & (it["dist_ref"] > 0)]
        lo = float(min(it[criterion].min(), it["dist_ref"].min(), 1e-16))
        hi = float(max(it[criterion].max(), it["dist_ref"].max(), 1.0))
        traces = [
            {
                "x": [lo, hi],
                "y": [lo, hi],
                "label": "error = criterion",
                "color": [0.3, 0.3, 0.3, 1.0],
                "marker": 0,
                "tags": ["all"],
            }
        ]
        for fam, g in it.groupby("family"):
            traces.append(
                {
                    "x": g[criterion].tolist(),
                    "y": g["dist_ref"].tolist(),
                    "label": fam,
                    **self.get_style(fam),
                }
            )
        return traces

    def get_metadata(self, df, algorithm, criterion):
        return {
            "title": f"{algorithm}: {criterion}",
            "xlabel": criterion,
            "ylabel": "Amari distance to the limit",
            "style": {"scale": "loglog", "lines": False},
        }


def thin(df, n_points=N_POINTS):
    """Up to ``n_points`` log-spaced iterates of each replayed run."""
    df = df[~df["solver_name"].str.startswith("Jade-eps")]
    parts = []
    for (dataset, objective, solver, _), run in df.groupby(RUN):
        run = run.sort_values("stop_val")
        k = np.unique(np.geomspace(1, len(run), n_points).astype(int)) - 1
        run = run.iloc[k].copy()
        run["algo"] = _algo(solver, objective)
        run["family"] = family(dataset)
        parts.append(run)
    cols = ["algo", "family", "stop_val", "dist_ref", *CRITERIA]
    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts)[[c for c in cols if c in parts[0]]]
