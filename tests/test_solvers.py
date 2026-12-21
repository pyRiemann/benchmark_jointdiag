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
