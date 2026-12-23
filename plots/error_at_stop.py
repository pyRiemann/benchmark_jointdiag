import numpy as np
from benchopt import BasePlot

from benchmark_utils.stopping import TOLS, algorithms, results_frame, stops

NAMES = {
    "crit": "own criterion",
    "step": "step",
    "step_corrected": "corrected step",
    "rel_grad": "relative gradient",
    "off_change": "off-diagonal change",
}


class Plot(BasePlot):
    """Error at the stop of the rule ``criterion <= tol``, against tol.

    For one algorithm, a curve per criterion: the 95th percentile over the
    runs of the Amari distance to the limit at the first iterate whose
    criterion is below tol, with the band from the median to the maximum.
    A calibrated criterion follows the line error = tol.
    """

    name = "Error at the stop"
    type = "scatter"
    options = {"algorithm": lambda df: algorithms(results_frame(df))}

    def _stops(self, df):
        # computed once for all the options of the same results
        if getattr(self, "_df", None) is not df:
            self._df, self._st = df, stops(results_frame(df))
        return self._st

    def plot(self, df, algorithm):
        st = self._stops(df)
        st = st[st["algo"] == algorithm]
        tols = sorted(TOLS)
        traces = [
            {
                "x": tols,
                "y": tols,
                "label": "error = tol",
                "color": [0.3, 0.3, 0.3, 1.0],
                "marker": 0,
                "tags": ["all"],
            }
        ]
        for crit, name in NAMES.items():
            g = st[st["crit"] == crit].groupby("tol")["err_stop"]
            if not len(g):
                continue
            q = {
                k: [_value(v) for v in agg.reindex(tols)]
                for k, agg in (
                    ("y", g.quantile(0.95)),
                    ("y_low", g.median()),
                    ("y_high", g.max()),
                )
            }
            traces.append(
                {"x": tols, **q, "label": name, **self.get_style(name)}
            )
        return traces

    def get_metadata(self, df, algorithm):
        return {
            "title": f"{algorithm}: error at the stop",
            "xlabel": "tol",
            "ylabel": "Amari distance to the limit (95th percentile)",
            "style": {"scale": "loglog"},
        }


def _value(v):
    return None if np.isnan(v) else float(v)
