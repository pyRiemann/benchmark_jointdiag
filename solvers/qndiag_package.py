from benchopt import safe_import_context

with safe_import_context() as import_ctx:
    import numpy as np
    from qndiag import qndiag

    from benchmark_utils.solver import AJDSolver


class Solver(AJDSolver):
    """qndiag from its package, to compare with solvers/qndiag.py."""

    name = "qndiag-package"

    references = [
        (
            "P. Ablin, J.F. Cardoso and A. Gramfort. Beyond Pham's algorithm "
            "for joint diagonalization. Proc. ESANN 2019. "
            "https://arxiv.org/abs/1811.11433"
        )
    ]

    def trajectory(self, n_iter):
        # returns (B, infos), not (D, B, infos) as its docstring says;
        # B_list holds the iterates before each step
        B, infos = qndiag(self.C, max_iter=n_iter, tol=0, return_B_list=True)
        n = self.C.shape[1]
        # its criterion, the relative gradient norm of each iterate but B
        crits = [g / np.sqrt(n) for g in infos["gradient_list"]]
        return [*infos["B_list"], B], [*crits, np.nan]
