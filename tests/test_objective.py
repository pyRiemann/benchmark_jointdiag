import numpy as np
import pytest

from datasets.simulated import Dataset
from objective import Objective


def test_objective_zero_at_exact_diagonalizer():
    """Without noise, B = inv(A) diagonalizes every matrix exactly."""
    data = Dataset(n_matrices=10, n_features=4, noise_level=0.0).get_data()
    objective = Objective(ortho=False)
    objective.set_data(**data)
    res = objective.evaluate_result(B=np.linalg.inv(data["A"]))
    assert res["value"] == pytest.approx(0.0, abs=1e-10)
    assert res["Amari distance"] == pytest.approx(0.0, abs=1e-10)
