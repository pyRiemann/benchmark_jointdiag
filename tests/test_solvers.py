import warnings

import numpy as np
import pytest
from conftest import get_class, get_data
from pyriemann.geometry.ajd import ajd_pham, uwedge
from qndiag import qndiag

Pham, UWedge, Jade, QNDiag, QNDiagPackage, JadeEps = (
    get_class("solver", name)
    for name in (
        "Pham",
        "U-WEDGE",
        "Jade",
        "qndiag",
        "qndiag-package",
        "Jade-eps",
    )
)

SOLVERS = [
    (Pham, False),
    (UWedge, False),
    (Jade, True),
    (QNDiag, False),
    (QNDiag, True),
    (QNDiagPackage, False),
]


def _data(cond=None):
    return get_data(n_matrices=10, n_features=3, noise_level=0.01, cond=cond)


def _fit(solver_class, ortho=False, n_iter_ref=30, cond=None):
    data = _data(cond)
    solver = solver_class.get_instance()
    solver.n_iter_ref = n_iter_ref
    solver.set_objective(C=data["C"], ortho=ortho)
    return solver, data


@pytest.mark.parametrize("ortho", [False, True])
def test_qndiag_replay_moves(ortho, objective_class):
    """benchopt evaluates get_result() at each callback: it must move."""
    solver, data = _fit(QNDiag, ortho)
    objective = objective_class.get_instance(ortho=ortho)
    objective.set_data(**data)
    values = []

    def callback():
        values.append(objective.evaluate_result(**solver.get_result()))
        return len(values) < 20

    solver.run(callback)
    assert len(values) == min(20, len(solver.iterates))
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
    # shorter when the algorithm reaches a fixed point, or jade stops
    n = len(solver.iterates)
    assert n == 31 or (n < 31 and solver.rows[0]["ref_converged"])
    assert np.isnan(solver.rows[0]["crit"])
    assert solver.rows[-1]["dist_ref"] < 1e-28  # B inv(B) is not exactly I
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        B, _ = solver_class.function(data["C"], eps=0, n_iter_max=5)
    np.testing.assert_allclose(solver.iterates[5], B)


@pytest.mark.parametrize(
    "solver_class, run",
    [
        (Pham, lambda C, eps: ajd_pham(C, eps=eps, n_iter_max=30)[0]),
        (UWedge, lambda C, eps: uwedge(C, eps=eps, n_iter_max=30)[0]),
        (QNDiagPackage, lambda C, eps: qndiag(C, tol=eps, max_iter=30)[0]),
    ],
)
def test_native_stop_rule(solver_class, run):
    """The first iterate whose criterion is below eps is the one returned."""
    solver, data = _fit(solver_class)
    crits = [row["crit"] for row in solver.rows]
    for j in [j for j in (0, 1, 2, 4) if np.isfinite(crits[j])][:3]:
        eps = crits[j] * 1.0001
        k = next(i for i, c in enumerate(crits) if c < eps)
        np.testing.assert_allclose(solver.iterates[k], run(data["C"], eps))


@pytest.mark.parametrize("solver_class, ortho", SOLVERS)
def test_limit_diagonalizes(solver_class, ortho):
    """Guards the convention D = B C B^T: a transposed B would not."""
    # an orthogonal mixing for the orthogonal problem; otherwise a fixed
    # condition number, as the noise floor of off_diag grows with it
    solver, _ = _fit(solver_class, ortho, cond=1.0 if ortho else 10.0)
    first, last = solver.rows[0], solver.rows[-1]
    assert last["off_diag"] < first["off_diag"] / 10


def test_jade_replay_has_no_native_criterion():
    """Replaying jade(eps=0) does not reproduce jade(eps): see Jade-eps."""
    solver, _ = _fit(Jade, ortho=True)
    assert all(np.isnan(row["crit"]) for row in solver.rows)


@pytest.mark.parametrize("eps", [1e-2, 1e-6])
def test_jade_eps_is_a_real_run(eps):
    from pyriemann.geometry.ajd import jade

    from benchmark_utils.criteria import amari_distance

    # 4 x 4: jade(eps=0) does not reach exactly zero rotations
    data = get_data(n_matrices=20, n_features=4, noise_level=0.01)
    solver = JadeEps.get_instance(eps=eps)
    solver.set_objective(C=data["C"], ortho=True)
    solver.run(None)
    res = solver.get_result()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        B, _ = jade(data["C"], eps=eps)
        B_lim, _ = jade(data["C"], eps=0, n_iter_max=1000)
    np.testing.assert_allclose(res["B"], B)
    assert res["row"]["dist_ref"] == pytest.approx(
        amari_distance(B, np.linalg.inv(B_lim))
    )
    assert res["row"]["n_iter"] >= 1
    # jade(eps=0) never stops by itself: the reference is cut at its fixed
    # point, as the replay of Jade
    assert res["row"]["ref_converged"] and res["row"]["ref_iter"] < 100


@pytest.mark.parametrize("solver_class", [Pham, QNDiag, QNDiagPackage])
def test_record_stops_at_a_fixed_point(solver_class):
    solver, _ = _fit(solver_class, n_iter_ref=5000)
    assert len(solver.iterates) < 5001
    row = solver.rows[0]
    assert row["ref_converged"] and row["ref_iter"] == len(solver.iterates) - 1
    assert row["ref_step"] < 1e-28


def test_rows_report_an_unconverged_reference():
    solver, _ = _fit(UWedge, n_iter_ref=3)
    for row in solver.rows:
        assert not row["ref_converged"] and row["ref_iter"] == 3
        assert row["ref_step"] > 1e-12
        assert row["ref_crit"] == solver.rows[-1]["crit"]
        assert row["ref_rel_grad"] == solver.rows[-1]["rel_grad"]


def test_qndiag_native_criterion():
    """Its gradient norm: as the package, and G - G^T for ortho."""
    package, _ = _fit(QNDiagPackage)
    reimplementation, _ = _fit(QNDiag)
    # equal above rounding: the iterates differ by about 1e-15
    ks = [k for k, row in enumerate(package.rows) if row["crit"] > 1e-8]
    assert len(ks) >= 3
    for k in ks:
        assert reimplementation.rows[k]["crit"] == pytest.approx(
            package.rows[k]["crit"], rel=1e-6
        )
    ortho, _ = _fit(QNDiag, ortho=True, n_iter_ref=200)
    crits = [row["crit"] for row in ortho.rows[:-1]]
    assert crits[-1] < 1e-8 < crits[0]
    # rel_grad does not vanish at the limit of the orthogonal problem
    assert ortho.rows[-1]["rel_grad"] > 1e-3


@pytest.mark.parametrize("scale", [1e-3, 1e3])
@pytest.mark.parametrize("solver_class, ortho", SOLVERS)
def test_solvers_do_not_depend_on_the_scale(solver_class, ortho, scale):
    """Stands for a scale axis in the grid: the criteria do not depend on the
    scale of C nor on that of the rows of B, so the rows would repeat."""
    from benchmark_utils.criteria import amari_distance

    C = _data()["C"]
    runs = []
    for C_s in (C, scale * C):
        solver = solver_class.get_instance()
        solver.n_iter_ref = 30
        solver.set_objective(C=C_s, ortho=ortho)
        runs.append(solver)
    base, scaled = runs
    # the cut at the fixed point depends on rounding: compare the prefix
    for k in range(min(len(base.iterates), len(scaled.iterates))):
        B_inv = np.linalg.inv(base.iterates[k])
        # equal up to the scale of the rows: qndiag differs by 1e-8
        assert amari_distance(scaled.iterates[k], B_inv) < 1e-12
        crit = base.rows[k]["crit"]
        if crit > 1e-6:  # the criterion of qndiag ortho is noise below
            assert scaled.rows[k]["crit"] == pytest.approx(crit, rel=1e-6)
