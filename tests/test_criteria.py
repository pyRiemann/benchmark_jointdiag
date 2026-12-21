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
