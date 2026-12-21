import numpy as np
import pytest

from datasets.simulated import Dataset
from objective import Objective
from solvers.qndiag import Solver as QNDiag


@pytest.mark.parametrize("ortho", [False, True])
def test_qndiag_callback_sees_the_iterates(ortho):
    """benchopt evaluates get_result() at each callback: it must move."""
    data = Dataset(n_matrices=10, n_features=3, noise_level=0.01).get_data()
    objective = Objective(ortho=ortho)
    objective.set_data(**data)
    solver = QNDiag()
    solver.set_objective(C=data["C"], ortho=ortho)
    values = []

    def callback():
        values.append(
            objective.evaluate_result(**solver.get_result())["value"]
        )
        return len(values) < 20

    solver.run(callback)
    assert values[-1] < values[0] - 1e-3


def test_qndiag_package_matches_the_reimplementation():
    from solvers.qndiag_package import Solver as QNDiagPackage

    data = Dataset(n_matrices=10, n_features=3, noise_level=0.01).get_data()
    package = QNDiagPackage()
    package.set_objective(C=data["C"], ortho=False)
    package.run(10)
    reimplementation = QNDiag()
    reimplementation.set_objective(C=data["C"], ortho=False)
    n_calls = []

    def callback():  # called before each iteration
        n_calls.append(1)
        return len(n_calls) <= 10

    reimplementation.run(callback)
    np.testing.assert_allclose(
        package.get_result()["B"], reimplementation.get_result()["B"]
    )
