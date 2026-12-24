"""Stops of each AJD function of pyRiemann with its current and proposed
defaults: the error at the stop and the iterations, one point per run.

Replays the rules of the summary table on the iterates of Pham and U-WEDGE
(``rule_stops``), and takes the real runs of ``jade(eps)`` (Jade-eps).
benchopt's HTML page has no plot of these settings.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import COLUMN, CRITERIA, OUT, args, results
from house_style import (
    GREYS,
    figsize,
    hollow,
    jitter,
    ref_line,
    save,
    text_legend,
    use,
)

from benchmark_utils.stopping import results_frame, rule_stops

OWN, CORRECTED = "own criterion", "corrected step"
# function: solver, decision, then (setting, criterion, tol, n_iter_max);
# the corrected step, in the Amari distance, is compared with eps²
FUNCTIONS = {
    "jade": (
        "Jade",
        "rule kept\neps $10^{-8}$\nn_iter_max 100 → 250",
        [
            ("default", OWN, 1e-8, 100),
            ("ajd()", OWN, 1e-6, 100),
            ("proposed", OWN, 1e-8, 250),
        ],
    ),
    "ajd_pham": (
        "Pham",
        "corrected step\neps $10^{-6}$ → $10^{-8}$\nn_iter_max 20 → 2500",
        [
            ("default", OWN, 1e-6, 20),
            ("ajd(),\nAJDC", OWN, 1e-6, 100),
            ("proposed", CORRECTED, 1e-16, 2500),
        ],
    ),
    "uwedge": (
        "U-WEDGE",
        "corrected step\neps $10^{-7}$ → $10^{-8}$\nn_iter_max 100 → 2000",
        [
            ("default", OWN, 1e-7, 100),
            ("ajd()", OWN, 1e-6, 100),
            ("proposed", CORRECTED, 1e-16, 2000),
        ],
    ),
}


def jade_stops(df, eps, n_iter_max):
    """Stops of the real runs of ``jade(eps)``, cut at ``n_iter_max``.

    The error of a run cut at the cap is that of the replay of ``jade(0)``
    at the same sweep, which also applies the rotations below ``eps``.
    """
    runs = df[df["solver_name"] == f"Jade-eps[eps={eps}]"]
    replay = df[df["solver_name"] == "Jade"]
    replay = replay.set_index(["dataset_name", "stop_val"])["dist_ref"]
    capped = runs["n_iter"] > n_iter_max
    return pd.DataFrame(
        {
            "dataset": runs["dataset_name"],
            "k_stop": np.minimum(runs["n_iter"], n_iter_max),
            "err_stop": [
                replay[d, n_iter_max] if c else e
                for d, c, e in zip(
                    runs["dataset_name"], capped, runs["dist_ref"]
                )
            ],
            "capped": capped,
        }
    )


def settings_stops(df):
    """One row per function, setting and run."""
    frames = []
    for func, (solver, _, settings) in FUNCTIONS.items():
        for x, (setting, crit, tol, cap) in enumerate(settings):
            st = (
                jade_stops(df, tol, cap)
                if solver == "Jade"
                else rule_stops(df, solver, COLUMN[crit], tol, cap)
            )
            frames.append(st.assign(function=func, x=x, crit=crit, cap=cap))
    return pd.concat(frames, ignore_index=True)


def draw(ax, st, column, seed):
    """Runs of one function: a point per setting, a line per run."""
    runs = st.pivot(index="dataset", columns="x", values=column)
    dx = dict(zip(runs.index, jitter(len(runs), 0.36, seed)))
    for dataset, y in runs.iterrows():
        ax.plot(
            y.index + dx[dataset], y, color=GREYS["fill"], lw=0.3, zorder=1
        )
    capped = []
    for (x, crit, flag), g in st.groupby(["x", "crit", "capped"]):
        cat = CRITERIA[crit]
        points = ax.scatter(
            x + g["dataset"].map(dx),
            g[column],
            s=9,
            marker=cat.marker,
            color=cat.color,
            linewidth=0.6,
            zorder=2,
        )
        if flag:
            capped.append(points)
    for (x, crit), g in st.groupby(["x", "crit"]):
        ax.hlines(
            g[column].median(),
            x - 0.3,
            x + 0.3,
            color=CRITERIA[crit].dark,
            lw=1.3,
            zorder=3,
        )
    return capped


use("report")
st = settings_stops(results_frame(results(args())))
fig, axes = plt.subplots(
    2,
    len(FUNCTIONS),
    figsize=figsize(140, 118),  # the text width of the report
    sharey="row",
    layout="constrained",
)
for j, (func, (_, decision, settings)) in enumerate(FUNCTIONS.items()):
    top, bottom = axes[:, j]
    s = st[st["function"] == func]
    top.set(yscale="log", ylim=(1e-26, 10))
    top.set_title(f"{func}: {decision}", fontsize=7)
    ref_line(top, 1e-16, "eps² = $10^{-16}$" if j == 2 else "")
    hollow(top, keep=draw(top, s, "err_stop", seed=j))
    bottom.set(yscale="log", ylim=(1, 5000))
    for x, (_, _, _, cap) in enumerate(settings):
        bottom.hlines(
            cap, x - 0.3, x + 0.3, color=GREYS["ref"], lw=0.7, ls=(0, (3, 2))
        )
        bottom.annotate(
            f"{cap}",
            (x, cap),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            color=GREYS["notes"],
            fontsize=5.5,
        )
    hollow(bottom, keep=draw(bottom, s, "k_stop", seed=j))
    for ax in (top, bottom):
        ax.set_xticks(range(3), [name for name, *_ in settings])
        ax.set_xlim(-0.5, 2.6)
axes[0, 0].set_ylabel("error at the stop\n(Amari distance to the limit)")
axes[1, 0].set_ylabel("iterations at the stop\n(dashes: n_iter_max)")
text_legend(fig, [CRITERIA[OWN], CRITERIA[CORRECTED]])
save(fig, OUT / "defaults")

summary = st.groupby(["function", "x"], sort=False).agg(
    err_median=("err_stop", "median"),
    err_max=("err_stop", "max"),
    k_median=("k_stop", "median"),
    k_max=("k_stop", "max"),
    capped=("capped", "sum"),
    runs=("k_stop", "size"),
)
print(summary.to_string(float_format="%.2g"))
