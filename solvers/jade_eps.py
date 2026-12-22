from benchopt import safe_import_context

with safe_import_context() as import_ctx:
    import warnings

    import numpy as np
    from benchopt.stopping_criterion import SingleRunCriterion
    from pyriemann.geometry.ajd import jade

    from benchmark_utils.criteria import trajectory_criteria
    from benchmark_utils.solver import PyRiemannAJD


class Solver(PyRiemannAJD):
    """jade stopped by its own rule, with tolerance ``eps``: real runs.

    The replay of jade with ``eps=0`` (solver Jade) does not reproduce
    ``jade(eps)``: jade tests the sines of a sweep before applying its
    rotations, so it returns the diagonalizer of the previous sweep, and
    with ``eps > 0`` it skips the rotations below ``eps`` in every sweep.
    The reference is the limit of that replay, cut at its fixed point.
    """

    name = "Jade-eps"
    function = jade
    ortho = True
    sampling_strategy = "run_once"
    stopping_criterion = SingleRunCriterion()  # deterministic: one run
    parameters = {"eps": [1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]}

    def set_objective(self, C, ortho):
        super().set_objective(C, ortho)  # the replay of jade(eps=0)
        self.B_ref = self.iterates[-1]
        self.reference = {
            k: v for k, v in self.rows[0].items() if k.startswith("ref_")
        }

    def run(self, _):
        sweeps = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Convergence not reached")
            self.B, _ = jade(
                self.C,
                eps=self.eps,
                n_iter_max=self.n_iter_ref,
                callback=lambda V, crit: sweeps.append(crit),
            )
        self.n_iter = len(sweeps)

    def get_result(self):
        row = trajectory_criteria(
            self.C, [self.B, self.B_ref], [np.nan, np.nan]
        )[0]
        return {
            "B": self.B,
            "row": {**row, "n_iter": self.n_iter, **self.reference},
        }
