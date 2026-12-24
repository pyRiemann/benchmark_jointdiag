"""Speed and precision of the AJD functions of pyRiemann: error against time
at the stop, one point per run, for each tested ``eps`` with the recommended
criterion and ``n_iter_max``, and for the current defaults. The time of a
run is divided by its time with the proposed defaults, on a linear axis.

The time of a stop is the setup and its iterations, timed on one core for
the size of the problem (``reports/iteration_time.py``): with the current
code for the current defaults, with the proposed one otherwise. Also writes
``data/time.csv``, the times at the stop that the report tabulates.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import OUT, args, results
from fig_defaults import (
    FUNCTIONS,
    KINDS,
    VERDICT,
    function_stops,
    jade_stops,
)
from house_style import (
    GREYS,
    Category,
    figsize,
    hollow,
    save,
    text_legend,
    use,
)

from benchmark_utils.stopping import results_frame, rule_stops, stop_time

# current defaults: name, eps and n_iter_max, own criterion compared with eps
CURRENT = {
    "jade": [("default", 1e-8, 100), ("ajd()", 1e-6, 100)],
    "ajd_pham": [("default", 1e-6, 20), ("ajd(), AJDC", 1e-6, 100)],
    "uwedge": [("default", 1e-7, 100), ("ajd()", 1e-6, 100)],
}


def current_stops(df, times, func, eps, cap):
    """Stops of a function with its own rule, as the current code runs it."""
    spec = FUNCTIONS[func]
    if spec["solver"] == "Jade":
        st = jade_stops(df, eps, cap)
    else:
        st = rule_stops(df, spec["solver"], "crit", eps, cap)
    return st.assign(time=stop_time(st, times, func, "current"))


def main():
    use("report")
    df = results_frame(results(args()))
    times = pd.read_csv(OUT.parent / "data" / "iteration_time.csv")
    fig, axes = plt.subplots(
        1,
        len(FUNCTIONS),
        figsize=figsize(140, 62),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    proposed = KINDS["tested, recommended"]
    current = KINDS["original, not selected"]
    table = []
    for ax, (func, spec) in zip(axes, FUNCTIONS.items()):
        crit, cap = spec["crit"][2], spec["cap"][2]
        values, _, recommended, _ = spec["eps"]
        stops = {
            eps: function_stops(df, times, func, crit, eps, cap).set_index(
                "dataset"
            )
            for eps in values
        }
        rec = stops[recommended]
        table.append(summary(rec, times, func, "proposed", cap))
        # each run against its own stop with the proposed defaults: the
        # times of the runs span four decades, the cost of eps does not
        ref = rec["time"]
        t = pd.concat([stops[e]["time"] / ref for e in values], axis=1)
        err = pd.concat([stops[e]["err_stop"] for e in values], axis=1)
        for dataset in t.index:
            ax.plot(
                t.loc[dataset],
                err.loc[dataset],
                color=GREYS["fill"],
                lw=0.3,
                zorder=1,
            )
        ax.scatter(
            np.ones(len(rec)),
            rec["err_stop"],
            s=6,
            marker=proposed.marker,
            color=proposed.color,
            linewidth=0.5,
            zorder=2,
        )
        for name, eps, c in CURRENT[func][::-1]:  # the default last
            st = current_stops(df, times, func, eps, c)
            table.append(summary(st, times, func, name, c, "current"))
        cur = st.set_index("dataset")
        ax.scatter(
            cur["time"] / ref,
            cur["err_stop"],
            s=6,
            marker=current.marker,
            color=current.color,
            linewidth=0.5,
            zorder=2,
        )
        # medians over the runs
        m = np.column_stack([t.median(), err.median()])
        ax.plot(
            m[:, 0],
            m[:, 1],
            color=GREYS["ink"],
            lw=0.9,
            marker="o",
            ms=3,
            mfc="white",
            mec=GREYS["ink"],
            zorder=3,
        )
        for (x, y), eps in zip(m, values):
            ax.annotate(
                f"$10^{{{round(np.log10(eps))}}}$",
                (x, y),
                xytext=(-4, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                bbox={"fc": "white", "ec": "none", "pad": 0.2, "alpha": 0.8},
                fontsize=5.5,
                color=proposed.dark if eps == recommended else GREYS["notes"],
                zorder=4,
            )
        ax.plot(
            (cur["time"] / ref).median(),
            cur["err_stop"].median(),
            marker="s",
            ms=4,
            mfc="white",
            mec=GREYS["ink"],
            mew=0.9,
            zorder=4,
        )
        hollow(ax)
        name = func.replace("_", r"\_")
        ax.set_title(rf"$\mathbf{{{name}}}$", fontsize=6.5)
        ax.set(yscale="log", ylim=(1e-26, 10), xlim=(0, None))
        print(
            func, "median relative time per eps:", t.median().round(2).tolist()
        )
    axes[1].set_xlabel("time at the stop, relative to the proposed defaults")
    axes[0].set_ylabel("error at the stop\n(Amari distance to the limit)")
    text_legend(
        fig,
        [
            Category("current default", VERDICT["not selected"], "s"),
            Category("proposed default", VERDICT["recommended"], "o"),
            Category("median per eps", GREYS["ink"], "o"),
        ],
    )
    save(fig, OUT / "tradeoff")
    table = pd.DataFrame(table)
    table.to_csv(OUT.parent / "data" / "time.csv", index=False)
    print(table.to_string(float_format="%.3g"))


def summary(st, times, func, setting, cap, code="proposed"):
    """Error and time at the stop over the runs of one setting, and the
    time of ``cap`` iterations on the largest problem timed."""
    t = times[(times["code"] == code) & (times["function"] == func)]
    return {
        "function": func,
        "setting": setting,
        "err_median": st["err_stop"].median(),
        "err_max": st["err_stop"].max(),
        "time_median_s": st["time"].median(),
        "time_max_s": st["time"].max(),
        "capped": int(st["capped"].sum()),
        "n_iter_max": cap,
        "time_cap_s": (t["setup_s"] + cap * t["iteration_s"]).max(),
    }


if __name__ == "__main__":
    main()
