import warnings

import numpy as np
import pytest
from pyriemann.geometry.ajd import ajd_pham

from datasets.simulated import Dataset
from objective import Objective
from solvers.jade import Solver as Jade
from solvers.pham import Solver as Pham
from solvers.qndiag import Solver as QNDiag
from solvers.qndiag_package import Solver as QNDiagPackage
from solvers.uwedge import Solver as UWedge


def _data():
    return Dataset(n_matrices=10, n_features=3, noise_level=0.01).get_data()


def _fit(solver_class, ortho=False, n_iter_ref=30):
    data = _data()
    solver = solver_class()
    solver.n_iter_ref = n_iter_ref
    solver.set_objective(C=data["C"], ortho=ortho)
    return solver, data


@pytest.mark.parametrize("ortho", [False, True])
def test_qndiag_replay_moves(ortho):
    """benchopt evaluates get_result() at each callback: it must move."""
    solver, data = _fit(QNDiag, ortho)
    objective = Objective(ortho=ortho)
    objective.set_data(**data)
    values = []

    def callback():
        values.append(objective.evaluate_result(**solver.get_result()))
        return len(values) < 20

    solver.run(callback)
    assert len(values) == 20
    assert values[-1]["value"] < values[0]["value"] - 1e-3
    assert values[-1]["dist_ref"] < values[0]["dist_ref"]


def test_qndiag_package_matches_the_reimplementation():
    package, _ = _fit(QNDiagPackage)
    reimplementation, _ = _fit(QNDiag)
    np.testing.assert_allclose(
        package.iterates[10], reimplementation.iterates[10]
    )


@pytest.mark.parametrize(
    "solver_class, ortho", [(Pham, False), (UWedge, False), (Jade, True)]
)
def test_pyriemann_trajectory(solver_class, ortho):
    solver, data = _fit(solver_class, ortho)
    # jade stops by itself once all its rotations are exactly zero
    n = len(solver.iterates)
    assert n == 31 or (n < 31 and solver.rows[-1]["crit"] == 0.0)
    assert np.isnan(solver.rows[0]["crit"])
    assert solver.rows[-1]["dist_ref"] < 1e-28  # B inv(B) is not exactly I
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        B, _ = solver_class.function(data["C"], eps=0, n_iter_max=5)
    np.testing.assert_allclose(solver.iterates[5], B)


def test_pham_native_stop_rule():
    """The first iterate whose criterion is below eps is the one returned."""
    solver, data = _fit(Pham)
    crits = [row["crit"] for row in solver.rows]
    eps = crits[2] * 1.0001
    k = next(i for i, c in enumerate(crits) if c < eps)
    B, _ = ajd_pham(data["C"], eps=eps, n_iter_max=30)
    np.testing.assert_allclose(solver.iterates[k], B)
