from benchopt import BaseSolver
from pyriemann.geometry.ajd import jade


class Solver(BaseSolver):
    name = "Jade"

    install_cmd = "conda"
    requirements = ["pyriemann"]
    test_config = {"objective": {"ortho": True}}  # only orthogonal

    def set_objective(self, C, ortho):
        self.C = C
        self.ortho = ortho

    def skip(self):
        if not self.objective_.ortho:
            return "Jade supports only orthogonal constraint."

    def run(self, n_iter):
        self.B, _ = jade(self.C, n_iter_max=n_iter)

    def get_result(self):
        return {"B": self.B}
