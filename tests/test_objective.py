import numpy as np
import pytest
from conftest import get_data


def test_objective_zero_at_exact_diagonalizer(objective_class):
    """Without noise, B = inv(A) diagonalizes every matrix exactly."""
    data = get_data(n_matrices=10, n_features=4, noise_level=0.0)
    objective = objective_class.get_instance(ortho=False)
    objective.set_data(**data)
    res = objective.evaluate_result(B=np.linalg.inv(data["A"]))
    assert res["value"] == pytest.approx(0.0, abs=1e-10)
    assert res["Amari distance"] == pytest.approx(0.0, abs=1e-10)


def test_simulated_draw_depends_on_the_repetition_only():
    """Seeded by benchopt: a new draw per repetition, the same draw for every
    parameter value, as with the fixed seed before."""
    params = {"n_matrices": 5, "n_features": 3}
    A0 = get_data(repetition=0, noise_level=0.0, **params)["A"]
    A1 = get_data(repetition=1, noise_level=0.0, **params)["A"]
    A0_noisy = get_data(repetition=0, noise_level=0.1, **params)["A"]
    assert not np.allclose(A0, A1)
    assert np.array_equal(A0, A0_noisy)
