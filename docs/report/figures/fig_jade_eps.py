"""Error of jade(eps) at its own stop against eps, one point per dataset.

Same data as the custom plot "jade(eps)" of benchopt.
"""

import matplotlib.pyplot as plt
from common import CRITERIA, FAMILIES, OUT, args, plot, results
from house_style import GREYS, figsize, hollow, save, use

use("report")
df = results(args())
fig, ax = plt.subplots(figsize=figsize("single", 62), layout="constrained")
shift = {f: 10.0 ** (0.18 * (i - 1)) for i, f in enumerate(FAMILIES)}  # dodge
for trace in plot("jade(eps)").plot(df):
    if trace["label"] in FAMILIES:
        x = [v * shift[trace["label"]] for v in trace["x"]]
        ax.scatter(
            x,
            trace["y"],
            s=10,
            marker=FAMILIES[trace["label"]],
            color=CRITERIA["own criterion"].color,
            label=trace["label"],
            zorder=3,
        )
    else:  # error = eps²
        ax.plot(
            trace["x"], trace["y"], color=GREYS["ref"], lw=0.7, ls=(0, (3, 2))
        )
        ax.annotate(
            "error = eps²",
            (trace["x"][0], trace["y"][0]),
            xytext=(4, -2),
            textcoords="offset points",
            color=GREYS["notes"],
            fontsize=6,
            va="top",
        )
ax.set(
    xscale="log",
    yscale="log",
    xlabel="eps of jade",
    ylabel="Amari distance to the limit",
)
hollow(ax)  # before the legend, so that its markers are hollow too
ax.legend(frameon=False, fontsize=6, loc="upper left", handletextpad=0.2)
save(fig, OUT / "jade_eps")
