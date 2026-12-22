from benchopt import safe_import_context

with safe_import_context() as import_ctx:
    import warnings

    import numpy as np
    from benchopt.stopping_criterion import SingleRunCriterion
    from pyriemann.geometry.ajd import jade

    from benchmark_utils.criteria import trajectory_criteria
    from benchmark_utils.solver import AJDSolver


class Solver(AJDSolver):
    """jade stopped by its own rule, with tolerance ``eps``: real runs.

    The replay of jade with ``eps=0`` (solver Jade) does not reproduce
    ``jade(eps)``: jade tests the sines of a sweep before applying its
    rotations, so it returns the diagonalizer of the previous sweep, and
    with ``eps > 0`` it skips the rotations below ``eps`` in every sweep.
    """

    name = "Jade-eps"
    ortho = True
    sampling_strategy = "run_once"
    stopping_criterion = SingleRunCriterion()  # deterministic: one run
    parameters = {"eps": [1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]}

    def set_objective(self, C, ortho):
        self.C = C
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Convergence not reached")
            # jade with eps=0 stops by itself once its rotations are zero
            sweeps = []
            self.B_ref, _ = jade(
                C,
                eps=0,
                n_iter_max=self.n_iter_ref,
                callback=lambda V, crit: sweeps.append(crit),
            )
        self.reference = {
            "ref_iter": len(sweeps),
            "ref_converged": len(sweeps) < self.n_iter_ref,
        }

    def run(self, _):
        n_sweeps = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Convergence not reached")
            self.B, _ = jade(
                self.C,
                eps=self.eps,
                n_iter_max=self.n_iter_ref,
                callback=lambda V, crit: n_sweeps.append(crit),
            )
        self.n_iter = len(n_sweeps)

    def get_result(self):
        row = trajectory_criteria(
            self.C, [self.B, self.B_ref], [np.nan, np.nan]
        )[0]
        return {
            "B": self.B,
            "row": {**row, "n_iter": self.n_iter, **self.reference},
        }
