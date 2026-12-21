import numpy as np
import pytest

from datasets.simulated import Dataset
from objective import Objective, amari_distance


def test_amari_distance_zero_for_permutation_and_scale():
    rng = np.random.RandomState(0)
    A = rng.randn(4, 4)
    P = np.eye(4)[[2, 0, 3, 1]] * np.array([1.0, -2.0, 0.5, 3.0])[:, None]
    W = P @ np.linalg.inv(A)
    assert amari_distance(W, A) == pytest.approx(0.0, abs=1e-12)
    assert amari_distance(np.eye(4), A) > 0.1


def test_objective_zero_at_exact_diagonalizer():
    """Without noise, B = inv(A) diagonalizes every matrix exactly."""
    data = Dataset(n_matrices=10, n_features=4, noise_level=0.0).get_data()
    objective = Objective(ortho=False)
    objective.set_data(**data)
    res = objective.evaluate_result(np.linalg.inv(data["A"]))
    assert res["value"] == pytest.approx(0.0, abs=1e-10)
    assert res["Amari distance"] == pytest.approx(0.0, abs=1e-10)
