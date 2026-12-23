"""The protocol on one run: Pham on the AJDC matrices of subject 7.

The error, the Amari distance to the last iterate, and three criteria along
the iterations, with where each criterion stops for tol = 1e-8. benchopt
draws the same curves in its default plot (objective_curve, one column each).
"""

import matplotlib.pyplot as plt
import numpy as np
from common import COLUMN, CRITERIA, OUT, args, results
from house_style import (
    GREYS,
    figsize,
    hollow,
    ref_line,
    save,
    text_legend,
    use,
)

from benchmark_utils.stopping import results_frame

DATASET = "BNCI2014_001[kind=ajdc,subject=7]"
TOL = 1e-8
K_MAX = 40

use("report")


def ratio(q):
    """Two significant digits, without an exponent below 1000."""
    return f"{q:.2g}" if q < 100 else f"{round(q, -1):.0f}"


df = results_frame(results(args()))
run = df[(df["dataset_name"] == DATASET) & (df["solver_name"] == "Pham")]
run = run.sort_values("stop_val")
run = run[run["stop_val"] <= K_MAX]
k = run["stop_val"].to_numpy()
err = run["dist_ref"].to_numpy(float)

fig, ax = plt.subplots(figsize=figsize("onehalf", 70), layout="constrained")
ax.plot(k, err, color=GREYS["ink"], lw=1.4, marker="o", ms=2.5, zorder=3)
ax.annotate(
    "error",
    (k[-1], err[-1]),
    xytext=(4, 4),
    textcoords="offset points",
    va="bottom",
    color=GREYS["ink"],
    fontsize=7,
)
names = ["own criterion", "step", "corrected step"]
for j, name in enumerate(names):
    cat = CRITERIA[name]
    c = run[COLUMN[name]].to_numpy(float)
    ax.plot(
        k,
        c,
        color=cat.color,
        lw=0.9,
        ls=(0, (4, 1.5)),
        marker=cat.marker,
        ms=2.5,
    )
    i = np.flatnonzero(c <= TOL)[0]
    ax.plot(
        k[i], err[i], ls="", marker=cat.marker, ms=6, color=cat.color, zorder=4
    )
    # the stops, large markers, listed in the empty corner
    ax.annotate(
        f"{name}: stops at $k^*={k[i]:.0f}$, error {ratio(err[i] / TOL)} tol",
        (0.03, 0.2 - 0.07 * j),
        xycoords="axes fraction",
        color=cat.dark,
        fontsize=6.5,
    )
ax.set(
    yscale="log",
    xlabel="iteration $k$",
    ylabel="Amari distance",
    xlim=(0, K_MAX),
    ylim=(1e-16, 3),
)
ref_line(ax, TOL, "tol = $10^{-8}$", where="start")
hollow(ax)
text_legend(ax, [CRITERIA[n] for n in names])
save(fig, OUT / "trajectory")
