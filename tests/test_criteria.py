import numpy as np
import pytest

from benchmark_utils.criteria import (
    amari_distance,
    corrected,
    off_diag,
    relative_gradient,
    trajectory_criteria,
)
from datasets.simulated import Dataset


def _data(noise_level=0.0, **kwargs):
    return Dataset(
        n_matrices=10, n_features=4, noise_level=noise_level, **kwargs
    ).get_data()


def test_amari_distance_zero_for_permutation_and_scale():
    rng = np.random.RandomState(0)
    A = rng.randn(4, 4)
    P = np.eye(4)[[2, 0, 3, 1]] * np.array([1.0, -2.0, 0.5, 3.0])[:, None]
    W = P @ np.linalg.inv(A)
    assert amari_distance(W, A) == pytest.approx(0.0, abs=1e-12)
    assert amari_distance(np.eye(4), A) > 0.1


def test_relative_gradient_and_off_diag_zero_at_exact_diagonalizer():
    data = _data()
    B = np.linalg.inv(data["A"])
    assert relative_gradient(B, data["C"]) == pytest.approx(0.0, abs=1e-10)
    assert off_diag(B, data["C"]) == pytest.approx(0.0, abs=1e-20)
    assert relative_gradient(np.eye(4), data["C"]) > 1e-2


@pytest.mark.parametrize("func", [relative_gradient, off_diag])
def test_criteria_do_not_depend_on_scale(func):
    data = _data(noise_level=0.1)
    B = np.random.RandomState(1).randn(4, 4)
    assert func(B, 1e6 * data["C"]) == pytest.approx(func(B, data["C"]))


def test_corrected_is_the_remaining_distance_of_a_geometric_sequence():
    rho = 0.3
    steps = rho ** np.arange(1, 6)
    # sum of the steps after step k: rho / (1 - rho) * steps[k]
    assert corrected(steps[3], steps[2]) == pytest.approx(
        steps[4:].sum() + steps[4] * rho / (1 - rho)
    )
    assert corrected(1.0, 0.5) == np.inf  # not contracting
    assert corrected(0.0, 0.5) == 0.0


def test_trajectory_criteria():
    data = _data(noise_level=0.01)
    rng = np.random.RandomState(2)
    iterates = [rng.randn(4, 4) for _ in range(3)]
    rows = trajectory_criteria(data["C"], iterates, [np.nan, 0.5, 0.1])
    assert len(rows) == 3
    assert np.isnan(rows[0]["step"]) and rows[2]["crit"] == 0.1
    assert rows[2]["dist_ref"] == pytest.approx(0.0, abs=1e-12)
    assert rows[1]["step"] == pytest.approx(
        amari_distance(iterates[1], np.linalg.inv(iterates[0]))
    )


def test_simulated_scale_and_cond():
    base, scaled = _data(noise_level=0.01), _data(noise_level=0.01, scale=1e3)
    np.testing.assert_allclose(scaled["C"], 1e3 * base["C"])
    A = _data(cond=100.0)["A"]
    assert np.linalg.cond(A) == pytest.approx(100.0)


def test_step_corrected_estimates_the_distance_to_the_limit():
    """Linear convergence of matrices: B_k = expm(sum_{j<=k} r^j S) B_0."""
    from scipy.linalg import expm

    rng = np.random.RandomState(3)
    S = rng.randn(4, 4)
    S -= np.diag(np.diag(S))  # off-diagonal: not a row scaling
    B0 = rng.randn(4, 4)
    r = 0.6
    partial = np.cumsum(r ** np.arange(80))
    iterates = [expm(1e-2 * p * S) @ B0 for p in partial]
    C = _data(noise_level=0.01)["C"]
    rows = trajectory_criteria(C, iterates, [np.nan] * len(iterates))
    for k in (5, 10, 15):
        ratio = rows[k]["step_corrected"] / rows[k]["dist_ref"]
        assert ratio == pytest.approx(1.0, rel=0.05)


def test_criteria_do_not_depend_on_the_row_scaling_of_b():
    """B is defined up to the scaling of its rows."""
    rng = np.random.RandomState(4)
    data = _data(noise_level=0.1)
    B = rng.randn(4, 4)
    L = np.diag([1e-3, 1.0, 10.0, 1e2])
    for func in (relative_gradient, off_diag):
        assert func(L @ B, data["C"]) == pytest.approx(func(B, data["C"]))
    assert amari_distance(L @ B, data["A"]) == pytest.approx(
        amari_distance(B, data["A"])
    )


def test_amari_distance_resolves_small_errors():
    rng = np.random.RandomState(5)
    E = rng.randn(4, 4)
    E -= np.diag(np.diag(E))
    # quadratic: twice the sum of the squared off-diagonal entries over 2n
    expected = 2 * np.sum(E**2) / (2 * 4)
    for t in (1e-4, 1e-10):
        assert amari_distance(np.eye(4) + t * E, np.eye(4)) == pytest.approx(
            t**2 * expected, rel=1e-3, abs=0
        )
