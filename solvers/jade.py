from benchopt import BaseSolver
from benchopt import safe_import_context

with safe_import_context() as import_ctx:
    try:  # pyRiemann >= 0.13
        from pyriemann.geometry.ajd import jade
        transpose_out = False
    except ImportError:  # rjd returns the transposed diagonalizer
        from pyriemann.utils.ajd import rjd as jade
        transpose_out = True


class Solver(BaseSolver):
    name = "Jade"

    install_cmd = 'conda'
    requirements = ['pyriemann']

    def set_objective(self, C, ortho):
        self.C = C
        self.ortho = ortho

    def skip(self, C, ortho):
        if not ortho:
            return True, "Jade supports only orthogonal constraint."
        return False, None

    def run(self, n_iter):
        self.B, _ = jade(self.C, n_iter_max=n_iter)
        if transpose_out:
            self.B = self.B.T

    def get_result(self):
        return dict(B=self.B)
