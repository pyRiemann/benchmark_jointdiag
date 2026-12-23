from benchopt import BaseSolver
from pyriemann.geometry.ajd import ajd_pham


class Solver(BaseSolver):
    name = "Pham"

    install_cmd = "conda"
    requirements = ["pyriemann"]

    def set_objective(self, C, ortho):
        self.C = C
        self.ortho = ortho

    def skip(self):
        if self.objective_.ortho:
            return "Pham does not support orthogonal constraint."

    def run(self, n_iter):
        self.B, _ = ajd_pham(self.C, n_iter_max=n_iter)

    def get_result(self):
        return {"B": self.B}
