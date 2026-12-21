import numpy as np
from benchopt import BaseObjective

from benchmark_utils.criteria import amari_distance


class Objective(BaseObjective):
    min_benchopt_version = "1.11"
    name = "Joint Diagonalization"
    url = "https://github.com/pyRiemann/benchmark_jointdiag"

    parameters = {"ortho": [False, True]}

    def __init__(self, ortho=False):
        self.ortho = ortho

    def set_data(self, C, A):
        self.C = C
        self.A = A

    def get_one_result(self):
        return {"B": np.eye(self.C.shape[1]), "row": None}

    def evaluate_result(self, B, row=None):
        """Pham's negative log-likelihood, errors and criteria of ``B``.

        ``row``: the candidate stopping criteria of ``B`` and its Amari
        distance to the limit of its run, computed by the solver.
        """
        if self.ortho:
            is_ortho = (
                np.linalg.norm(B @ B.T - np.eye(len(B)), ord=np.inf) < 1e-6
            )
            if not is_ortho:
                return np.inf  # constraint is violated
        D = B @ self.C @ B.T  # diagonalization with B
        n_matrices, _, _ = D.shape
        diagonals = np.diagonal(D, axis1=1, axis2=2)
        nll = np.sum(np.log(diagonals))
        for Di in D:
            nll -= np.linalg.slogdet(Di)[1]
        nll /= 2 * n_matrices
        row = row or {}
        # benchopt drops the runs whose monitored value is NaN
        monitor = row.get("dist_ref", 0.0)
        return {
            "value": nll,  # negative log-likelihood
            "Amari distance": (
                np.nan if self.A is None else amari_distance(B, self.A)
            ),
            **row,
            "monitor": monitor,
        }

    def get_objective(self):
        return {"C": self.C, "ortho": self.ortho}
