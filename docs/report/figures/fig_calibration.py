"""Amari distance to the limit against three criteria, at each iterate.

Same data as the custom plot "Error against criterion" of benchopt: up to 60
log-spaced iterates per run, all the datasets together.
"""

import matplotlib.pyplot as plt
import numpy as np
from common import ALGORITHMS, COLUMN, CRITERIA, OUT, args, plot, results
from house_style import GREYS, figsize, save, use

use("report")
df = results(args())
p = plot("Error against criterion")
names = ["own criterion", "step", "corrected step"]
lim = (1e-32, 10)
fig, axes = plt.subplots(
    len(ALGORITHMS),
    len(names),
    figsize=figsize("double", 215),
    sharex=True,
    sharey=True,
    layout="constrained",
)
for i, algo in enumerate(ALGORITHMS):
    for j, name in enumerate(names):
        ax = axes[i, j]
        diag = np.array(lim)
        ax.fill_between(
            diag, diag, lim[1], color=GREYS["guide"], lw=0, zorder=0
        )
        ax.plot(
            diag, diag, color=GREYS["ref"], lw=0.7, ls=(0, (3, 2)), zorder=1
        )
        clouds = [
            t
            for t in p.plot(df, algorithm=algo, criterion=COLUMN[name])
            if t["label"] != "error = criterion"
        ]
        if not clouds:
            ax.text(
                0.68,
                0.3,
                "no criterion of its own\nin the replay (Figure 4)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=GREYS["notes"],
                fontsize=6.5,
            )
        for t in clouds:
            cat = CRITERIA[name]
            ax.scatter(
                t["x"],
                t["y"],
                s=3,
                marker=cat.marker,
                facecolor="none",
                edgecolor=cat.color,
                linewidth=0.4,
                alpha=0.5,
                rasterized=True,
                zorder=2,
            )
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
        ax.set_xticks([1e-30, 1e-20, 1e-10, 1])
        ax.set_yticks([1e-30, 1e-20, 1e-10, 1])
        if i == 0:
            ax.set_title(name, color=CRITERIA[name].dark)
        if j == 0:
            ax.set_ylabel(f"{algo}\nerror")
        if i == len(ALGORITHMS) - 1:
            ax.set_xlabel("criterion")
        if (i, j) == (0, 1):
            ax.text(
                0.05,
                0.92,
                "early",
                transform=ax.transAxes,
                color=GREYS["notes"],
                fontsize=6.5,
                va="top",
            )
            ax.text(
                0.95,
                0.06,
                "late",
                transform=ax.transAxes,
                color=GREYS["notes"],
                fontsize=6.5,
                ha="right",
            )
save(fig, OUT / "calibration")
