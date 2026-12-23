import numpy as np
import pandas as pd
import pytest

from tests.conftest import BENCHMARK


def plot_instance(name):
    plots = BENCHMARK._get_plots_classes()
    return next(p for p in plots if p.name == name).get_instance()


def results(n_iter=30, solver="Pham", dataset="Simulated[n_features=5]"):
    """Results of one replayed run as benchopt reads them: error 10^-k."""
    err = 10.0 ** -np.arange(n_iter, dtype=float)
    return pd.DataFrame(
        {
            "dataset_name": dataset,
            "objective_name": "Joint Diagonalization[ortho=False]",
            "solver_name": solver,
            "idx_rep": 0,
            "stop_val": np.arange(n_iter),
            "objective_dist_ref": err,
            "objective_step_corrected": err,  # calibrated
            "objective_step": 10.0 ** -(np.arange(n_iter) - 2.0),  # late
            "objective_crit": np.nan,  # no criterion of its own
            "objective_ref_iter": n_iter - 1,
            "objective_ref_converged": True,
        }
    )


def test_custom_plots_are_valid():
    BENCHMARK.check_plots()


def test_error_at_stop_is_tol_for_a_calibrated_criterion():
    traces = plot_instance("Error at the stop").plot(
        results(), algorithm="Pham"
    )
    by_label = {t["label"]: t for t in traces}
    assert set(by_label) == {"error = tol", "step", "corrected step"}
    np.testing.assert_allclose(
        by_label["corrected step"]["y"], by_label["error = tol"]["y"]
    )
    np.testing.assert_allclose(
        by_label["step"]["y"], np.array(by_label["error = tol"]["y"]) / 100
    )


def test_error_against_criterion_thins_long_runs():
    plot = plot_instance("Error against criterion")
    df = results(n_iter=300)
    df["objective_dist_ref"] = df["objective_step_corrected"] = np.geomspace(
        1, 1e-30, 300
    )
    traces = plot.plot(df, algorithm="Pham", criterion="step_corrected")
    (cloud,) = [t for t in traces if t["label"] == "Simulated"]
    assert 20 <= len(cloud["x"]) <= 60
    assert plot.plot(df, algorithm="Pham", criterion="crit") == []  # all NaN


@pytest.mark.parametrize("eps", [1e-4, 1e-8])
def test_jade_eps_points(eps):
    df = results(n_iter=1, solver=f"Jade-eps[eps={eps}]")
    df["objective_dist_ref"] = eps**2
    traces = plot_instance("jade(eps)").plot(df)
    assert traces[1]["x"] == [eps] and traces[1]["y"] == [eps**2]
