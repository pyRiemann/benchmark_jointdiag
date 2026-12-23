"""Error at the stop, divided by tol, of each criterion and algorithm.

Same data as the custom plot "Error at the stop" of benchopt: the 95th
percentile over the 54 runs, here divided by tol.
"""

import matplotlib.pyplot as plt
import numpy as np
from common import ALGORITHMS, CRITERIA, OUT, args, plot, results
from house_style import figsize, hollow, ref_line, save, text_legend, use

use("report")
df = results(args())
p = plot("Error at the stop")
fig, axes = plt.subplots(
    1,
    len(ALGORITHMS),
    figsize=figsize("double", 62),
    sharey=True,
    layout="constrained",
)
for ax, algo in zip(axes, ALGORITHMS):
    for trace in p.plot(df, algorithm=algo):
        if trace["label"] not in CRITERIA:
            continue
        cat = CRITERIA[trace["label"]]
        x = np.array(trace["x"], float)
        y = np.array([np.nan if v is None else v for v in trace["y"]]) / x
        ax.plot(x, y, color=cat.color, marker=cat.marker, ms=3.5, lw=1)
    ax.set(xscale="log", yscale="log", title=algo, ylim=(1e-12, 1e8))
    ax.set_xticks([1e-16, 1e-12, 1e-8, 1e-4])
    ax.set_xlabel("tol")
    ref_line(ax, 1, "error = tol" if ax is axes[-1] else "")
    hollow(ax)
axes[0].set_ylabel("error at the stop / tol\n(95th percentile)")
text_legend(fig, CRITERIA.values())
save(fig, OUT / "stops")
