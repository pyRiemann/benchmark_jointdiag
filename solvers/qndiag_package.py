from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    from qndiag import qndiag


class Solver(BaseSolver):
    """qndiag from its package, to compare with solvers/qndiag.py."""

    name = "qndiag-package"

    references = [
        (
            "P. Ablin, J.F. Cardoso and A. Gramfort. Beyond Pham's algorithm "
            "for joint diagonalization. Proc. ESANN 2019. "
            "https://arxiv.org/abs/1811.11433"
        )
    ]

    def set_objective(self, C, ortho):
        self.C = C
        self.ortho = ortho

    def skip(self):
        if self.objective_.ortho:
            return "The qndiag package does not support orthogonal constraint."

    def run(self, n_iter):
        # returns (B, infos), not (D, B, infos) as its docstring says
        self.B, _ = qndiag(self.C, max_iter=n_iter, tol=0)

    def get_result(self):
        return {"B": self.B}
