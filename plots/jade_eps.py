from benchopt import BasePlot

from benchmark_utils.stopping import family, results_frame


class Plot(BasePlot):
    """Amari distance of ``jade(eps)`` to the limit of ``jade(0)``.

    One point per dataset and ``eps``, one colour per family of datasets.
    jade stops when the sines of its rotations are not above ``eps``, so
    its error should scale as ``eps**2``, the line drawn for reference.
    """

    name = "jade(eps)"
    type = "scatter"
    options = {}

    def plot(self, df):
        df = results_frame(df)
        runs = df[df["solver_name"].str.startswith("Jade-eps")].copy()
        runs["eps"] = (
            runs["solver_name"].str.extract(r"eps=([^\],]+)")[0].astype(float)
        )
        eps = sorted(runs["eps"].unique())
        traces = [
            {
                "x": eps,
                "y": [e**2 for e in eps],
                "label": "error = eps²",
                "color": [0.3, 0.3, 0.3, 1.0],
                "marker": 0,
                "tags": ["all"],
            }
        ]
        runs["family"] = runs["dataset_name"].map(family)
        for fam, g in runs.groupby("family"):
            g = g.sort_values("eps")
            traces.append(
                {
                    "x": g["eps"].tolist(),
                    "y": g["dist_ref"].tolist(),
                    "label": fam,
                    **self.get_style(fam),
                }
            )
        return traces

    def get_metadata(self, df):
        return {
            "title": "jade(eps): error at its own stop",
            "xlabel": "eps",
            "ylabel": "Amari distance to the limit of jade(0)",
            "style": {"scale": "loglog", "lines": False},
        }
