import numpy as np
import pandas as pd
import pytest

from benchmark_utils.stopping import (
    jade_eps_table,
    problem_size,
    reference_table,
    rule_stops,
    stop_time,
    stops,
    summarize,
)


def _run(crit, err, solver="Pham", ortho=False, dataset="D"):
    """Rows of one replayed run, as load() returns them."""
    return pd.DataFrame(
        {
            "dataset_name": dataset,
            "objective_name": f"Joint Diagonalization[ortho={ortho}]",
            "solver_name": solver,
            "idx_rep": 0,
            "stop_val": np.arange(len(err)),
            "crit": crit,
            "step": np.nan,
            "dist_ref": err,
            "ref_iter": len(err) - 1,
            "ref_converged": True,
        }
    )


def test_stop_at_the_first_iterate_below_tol():
    run = _run([np.nan, 1e-1, 1e-3, 1e-5], [1.0, 1e-2, 1e-4, 1e-8])
    st = stops(run, tols=(1e-2, 1e-6)).set_index(["crit", "tol"])
    assert st.loc[("crit", 1e-2), "k_stop"] == 2
    assert st.loc[("crit", 1e-2), "err_stop"] == 1e-4
    # never below: no stop, and no error at the stop
    assert np.isnan(st.loc[("crit", 1e-6), "k_stop"])
    assert np.isnan(st.loc[("crit", 1e-6), "err_stop"])
    # a criterion that the run does not report gives no row
    assert "step" not in st.index.get_level_values("crit")


def test_rule_stops_at_the_cap():
    run = _run([np.nan, 1e-1, 1e-3, 1e-5], [1.0, 1e-2, 1e-4, 1e-8])
    st = rule_stops(run, "Pham", "crit", tol=1e-2, n_iter_max=10)
    assert st[["k_stop", "err_stop", "capped"]].values.tolist() == [
        [2, 1e-4, False]
    ]
    # below tol only after n_iter_max: the function warns at n_iter_max
    st = rule_stops(run, "Pham", "crit", tol=1e-2, n_iter_max=1)
    assert st[["k_stop", "err_stop", "capped"]].values.tolist() == [
        [1, 1e-2, True]
    ]


def test_qndiag_is_labelled_by_problem():
    df = pd.concat(
        [
            _run([1e-1, 1e-3], [1e-1, 1e-6], solver="qndiag", ortho=True),
            _run([1e-1, 1e-3], [1e-1, 1e-6], solver="qndiag"),
            _run([1e-1, 1e-3], [1e-1, 1e-6], solver="Jade", ortho=True),
        ]
    )
    algos = set(stops(df, tols=(1e-2,))["algo"])
    assert algos == {"qndiag ortho", "qndiag", "Jade"}


def test_summary_over_runs():
    df = pd.concat(
        [
            _run([1e-1, 1e-3], [1e-1, 1e-6], dataset="D1"),
            _run([1e-1, 1e-1], [1e-1, 1e-6], dataset="D2"),  # never stops
        ]
    )
    summary = summarize(stops(df, tols=(1e-2,)))
    row = summary.loc[("Pham", "crit", 1e-2)]
    assert row["runs"] == 2
    assert row["never_pct"] == 50
    assert row["err_stop_median"] == pytest.approx(1e-6)
    assert row["k_stop_median"] == 1


def test_jade_eps_table():
    df = pd.DataFrame(
        {
            "dataset_name": ["D", "D"],
            "objective_name": ["Joint Diagonalization[ortho=True]"] * 2,
            "solver_name": ["Jade-eps[eps=0.01]", "Jade-eps[eps=1e-08]"],
            "idx_rep": 0,
            "stop_val": 0,
            "dist_ref": [1e-3, 1e-20],
            "n_iter": [2.0, 7.0],
        }
    )
    table = jade_eps_table(df).set_index("eps")
    assert table.loc[1e-8, "dist_ref_max"] == 1e-20
    assert table.loc[1e-2, "n_iter_median"] == 2


def test_rel_grad_only_for_the_likelihood():
    """Jade, U-WEDGE and qndiag ortho do not minimize Pham's likelihood:
    its gradient does not vanish at their limits."""
    df = pd.concat(
        [
            _run([1e-1, 1e-3], [1e-1, 1e-6], solver=s, ortho=o)
            for s, o in [("U-WEDGE", False), ("qndiag", True), ("Pham", False)]
        ]
    ).assign(rel_grad=[1e-1, 1e-3] * 3)
    st = stops(df, tols=(1e-2,))
    assert set(st.loc[st["crit"] == "rel_grad", "algo"]) == {"Pham"}


def test_reference_table():
    converged = _run([1e-1, 1e-3], [1e-1, 0.0], dataset="D1")
    capped = _run([1e-1, 1e-3], [1e-1, 0.0], dataset="D2")
    capped["ref_converged"] = False
    df = pd.concat([converged, capped])
    df["ref_step"] = np.where(df["dataset_name"] == "D2", 1e-22, 0.0)
    df["ref_rel_grad"] = np.nan
    row = reference_table(df).set_index("algo").loc["Pham"]
    assert row["runs"] == 2
    assert row["converged"] == 1
    # the last step of the capped run only
    assert row["capped_step_max"] == 1e-22


def test_stop_time():
    datasets = [
        "Simulated[cond=None,n_features=5,n_matrices=20,noise_level=0.1]",
        "BNCI2014_001[kind=ajdc,subject=3]",
    ]
    assert [problem_size(d) for d in datasets] == [(20, 5), (11, 22)]
    times = pd.DataFrame(
        {
            "code": "proposed",
            "function": "uwedge",
            "n_matrices": [11, 20],
            "n": [22, 5],
            "setup_s": [1.0, 0.5],
            "iteration_s": [0.1, 0.01],
        }
    )
    st = pd.DataFrame({"dataset": datasets, "k_stop": [100, 10]})
    t = stop_time(st, times, "uwedge", "proposed")
    assert t == pytest.approx([0.5 + 1.0, 1.0 + 1.0])
