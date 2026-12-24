"""Choice of each parameter of the AJD functions of pyRiemann: one row per
parameter, the two others at their recommended values, one point per run.

Rows: the criterion and ``eps`` (error at the stop), ``n_iter_max``
(iterations, then time at the stop). Colour: verdict on the value (kept,
recommended, not selected); marker: original value of pyRiemann (square,
in the function or in ``ajd``) or tested one (circle); filled: the run
reaches ``n_iter_max``. The replayed criteria are compared with eps², as in
the tables of the report; ``jade`` keeps its sine, compared with ``eps`` in
the real runs of ``jade(eps)`` (Jade-eps). benchopt's HTML page has no plot
of these settings.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import COLUMN, OUT, args, results
from house_style import (
    GREYS,
    Category,
    figsize,
    hollow,
    jitter,
    ref_line,
    save,
    text_legend,
    use,
)

from benchmark_utils.stopping import results_frame, rule_stops, stop_time

OWN, STEP, CORR = "own criterion", "step", "corrected step"
OFF, GRAD = "off-diagonal change", "relative gradient"
SHORT = {
    OWN: "own",
    STEP: "step",
    CORR: "corr.\nstep",
    OFF: "off-\ndiag.",
    GRAD: "rel.\ngrad.",
}
# provisional colours, until Sylvain agrees on a palette.py
VERDICT = {
    "kept": "#009E73",
    "recommended": "#D55E00",
    "not selected": "#6F787E",
}
ORIGIN = {"original": "s", "tested": "o"}
# two encodings share colours and markers, which palette() forbids
KINDS = {
    f"{o}, {v}": Category(f"{o}, {v}", VERDICT[v], ORIGIN[o])
    for o, v in [
        ("original", "kept"),
        ("original", "not selected"),
        ("tested", "recommended"),
        ("tested", "not selected"),
    ]
}
# per parameter: tested values, original ones, recommended one, decision
FUNCTIONS = {
    "jade": {
        "solver": "Jade",
        "crit": ([OWN, STEP, CORR, OFF], [OWN], OWN, "sine kept"),
        "eps": (
            [1e-4, 1e-6, 1e-8, 1e-10],
            [1e-6, 1e-8],
            1e-8,
            "$10^{-8}$ kept",
        ),
        "cap": ([100, 250, 500], [100], 250, "100 → 250"),
    },
    "ajd_pham": {
        "solver": "Pham",
        "crit": (
            [OWN, STEP, CORR, OFF, GRAD],
            [OWN],
            CORR,
            "own → corr. step",
        ),
        "eps": (
            [1e-4, 1e-6, 1e-8, 1e-10],
            [1e-6],
            1e-8,
            "$10^{-6}$ → $10^{-8}$",
        ),
        "cap": ([20, 100, 250, 500, 1000, 2500], [20, 100], 2500, "20 → 2500"),
    },
    "uwedge": {
        "solver": "U-WEDGE",
        "crit": ([OWN, STEP, CORR, OFF], [OWN], CORR, "own → corr. step"),
        "eps": (
            [1e-4, 1e-6, 1e-7, 1e-8, 1e-10],
            [1e-6, 1e-7],
            1e-8,
            "$10^{-7}$ → $10^{-8}$",
        ),
        "cap": ([100, 250, 500, 1000, 2000], [100], 2000, "100 → 2000"),
    },
}
ERROR = "error at the stop\n(Amari distance to the limit)"
ROWS = [  # parameter, measure, y label
    ("crit", "err_stop", ERROR),
    ("eps", "err_stop", ERROR),
    ("cap", "k_stop", "iterations at the stop"),
    ("cap", "time", "time at the stop (s)"),
]
NAME = {"crit": "criterion", "eps": "eps", "cap": "n_iter_max"}


def kind(value, originals, recommended):
    """Category of a value: its origin and the verdict on it."""
    origin = "original" if value in originals else "tested"
    if value == recommended:
        verdict = "kept" if origin == "original" else "recommended"
    else:
        verdict = "not selected"
    return KINDS[f"{origin}, {verdict}"]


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
            "dataset": runs["dataset_name"].to_numpy(),
            "k_stop": np.minimum(runs["n_iter"], n_iter_max).to_numpy(),
            "err_stop": [
                replay[d, n_iter_max] if c else e
                for d, c, e in zip(
                    runs["dataset_name"], capped, runs["dist_ref"]
                )
            ],
            "capped": capped.to_numpy(),
        }
    )


def function_stops(df, times, func, crit, eps, cap):
    """Stops of the runs of a function with one setting, and their time."""
    solver = FUNCTIONS[func]["solver"]
    if solver == "Jade" and crit == OWN:
        st = jade_stops(df, eps, cap)
    else:  # replayed criteria, in the Amari distance
        st = rule_stops(df, solver, COLUMN[crit], eps**2, cap)
    return st.assign(time=stop_time(st, times, func, "proposed"))


def row_stops(df, times, func, param):
    """Stops of a function for each tested value of one parameter, the
    others at their recommended values."""
    spec = FUNCTIONS[func]
    rec = {p: spec[p][2] for p in ("crit", "eps", "cap")}
    frames = []
    for x, value in enumerate(spec[param][0]):
        st = function_stops(df, times, func, **(rec | {param: value}))
        frames.append(st.assign(x=x, value=str(value)))
    return pd.concat(frames, ignore_index=True)


def label(value):
    """Tick label of a tested value."""
    if isinstance(value, str):
        return SHORT[value]
    if value < 1:
        return f"$10^{{{round(np.log10(value))}}}$"
    return str(value)


def draw(ax, st, column, spec, lines, seed):
    """Runs of one function: a point per value, a grey line per run."""
    values, originals, recommended, _ = spec
    runs = st.pivot(index="dataset", columns="x", values=column)
    dx = dict(zip(runs.index, jitter(len(runs), 0.36, seed)))
    if lines:
        for dataset, y in runs.iterrows():
            ax.plot(
                y.index + dx[dataset], y, color=GREYS["fill"], lw=0.3, zorder=1
            )
    capped = []
    for (x, flag), g in st.groupby(["x", "capped"]):
        cat = kind(values[x], originals, recommended)
        points = ax.scatter(
            x + g["dataset"].map(dx),
            g[column],
            s=8,
            marker=cat.marker,
            color=cat.color,
            linewidth=0.6,
            zorder=2,
        )
        if flag:
            capped.append(points)
    for x, g in st.groupby("x"):
        cat = kind(values[x], originals, recommended)
        ax.hlines(
            g[column].median(),
            x - 0.3,
            x + 0.3,
            color=cat.dark,
            lw=1.3,
            zorder=3,
        )
    ax.set_xticks(range(len(values)), [label(v) for v in values], fontsize=5.5)
    ax.set_xlim(-0.6, len(values) - 0.4)
    return capped


def marks(ax, levels, text=None):
    """Short dashes at a level per value: eps² or n_iter_max."""
    for x, level in enumerate(levels):
        ax.hlines(
            level, x - 0.3, x + 0.3, color=GREYS["ref"], lw=0.7, ls=(0, (3, 2))
        )
        if text:
            ax.annotate(
                text(level),
                (x, level),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                color=GREYS["notes"],
                fontsize=5,
            )


def main():
    use("report")
    df = results_frame(results(args()))
    times = pd.read_csv(OUT.parent / "data" / "iteration_time.csv")
    fig, axes = plt.subplots(
        len(ROWS),
        len(FUNCTIONS),
        figsize=figsize(140, 200),  # the text width of the report
        sharey="row",
        layout="constrained",
    )
    rows = []
    for j, func in enumerate(FUNCTIONS):
        spec = FUNCTIONS[func]
        for i, (param, column, ylabel) in enumerate(ROWS):
            ax = axes[i, j]
            st = row_stops(df, times, func, param)
            name = func.replace("_", r"\_")
            ax.set_title(
                rf"$\mathbf{{{name}}}$" f"\n{NAME[param]}: {spec[param][3]}",
                fontsize=6.5,
            )
            ax.set_yscale("log")
            if column == "err_stop":
                ax.set_ylim(1e-26, 10)
            if param == "crit":
                ref_line(ax, 1e-16, "eps² = $10^{-16}$" if j == 2 else "")
            elif param == "eps":
                marks(ax, [v**2 for v in spec["eps"][0]])
            elif column == "k_stop":
                ax.set_ylim(1, 1e4)
                marks(ax, spec["cap"][0], str)
            lines = param != "crit"
            hollow(ax, keep=draw(ax, st, column, spec[param], lines, seed=j))
            if j == 0:
                ax.set_ylabel(ylabel)
            if i < 3:
                rows.append(st.assign(function=func, param=param))
    text_legend(fig, list(KINDS.values()))
    save(fig, OUT / "defaults")

    summary = (
        pd.concat(rows)
        .groupby(["function", "param", "value"], sort=False)
        .agg(
            err_median=("err_stop", "median"),
            err_max=("err_stop", "max"),
            k_median=("k_stop", "median"),
            k_max=("k_stop", "max"),
            t_median=("time", "median"),
            t_max=("time", "max"),
            capped=("capped", "sum"),
        )
    )
    print(summary.to_string(float_format="%.2g"))


if __name__ == "__main__":
    main()
