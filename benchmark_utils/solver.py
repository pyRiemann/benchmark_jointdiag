import warnings

import numpy as np
from benchopt import BaseSolver
from benchopt.stopping_criterion import NoCriterion

from benchmark_utils.criteria import trajectory_criteria

N_FIXED = 3  # iterations without change that make a fixed point


def at_fixed_point(iterates):
    """Whether the last ``N_FIXED`` iterations left B unchanged, to rounding.

    Parameters
    ----------
    iterates : list of ndarray, shape (n, n)

    Returns
    -------
    fixed : bool
    """
    if len(iterates) <= N_FIXED:
        return False
    tiny = 4 * np.finfo(float).eps
    return all(
        np.max(np.abs(iterates[-j] - iterates[-j - 1]))
        <= tiny * np.max(np.abs(iterates[-j]))
        for j in range(1, N_FIXED + 1)
    )


class AJDSolver(BaseSolver):
    """Record the iterates of one run of an AJD algorithm, then replay them.

    ``trajectory`` runs the algorithm once, without stopping, up to
    ``n_iter_ref`` iterations or a fixed point, and returns its iterates
    with the value of its stopping criterion. The last iterate is the
    reference, the limit of the algorithm; every row reports whether it
    converged (``ref_converged``, ``ref_iter``, ``ref_step``,
    ``ref_rel_grad``, ``ref_crit``). ``run`` replays the iterates and
    benchopt evaluates each of them, with the candidate criteria computed
    in ``set_objective``.
    """

    sampling_strategy = "callback"
    # evaluate every recorded iterate: the replay of the record ends the run
    stopping_criterion = NoCriterion(key_to_monitor="monitor")

    @staticmethod
    def get_next(stop_val):
        return stop_val + 1  # every iteration

    n_iter_ref = 5000  # most iterations of the recorded run
    ortho = False  # True: orthogonal AJD only; None: both problems

    def skip(self):
        if self.ortho is not None and self.objective_.ortho != self.ortho:
            kind = "orthogonal" if self.ortho else "non-orthogonal"
            return f"{self.name} solves {kind} AJD only"

    def trajectory(self, n_iter):
        """Iterates ``B_0, ..., B_K`` and the stopping criterion of each.

        Returns
        -------
        iterates : list of ndarray, shape (n, n)
        crits : list of float
            NaN for an algorithm without a criterion of its own.
        """
        raise NotImplementedError

    def set_objective(self, C, ortho):
        self.C, self.ortho_problem = C, ortho
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Convergence not reached")
            iterates, crits = self.trajectory(self.n_iter_ref)
        # cut at the first fixed point: a trajectory may run past it
        for k in range(N_FIXED + 1, len(iterates) + 1):
            if at_fixed_point(iterates[:k]):
                iterates, crits = iterates[:k], crits[:k]
                break
        self.iterates = iterates
        self.rows = trajectory_criteria(C, iterates, crits)
        last = self.rows[-1]
        reference = {
            "ref_iter": len(iterates) - 1,
            "ref_converged": at_fixed_point(iterates)
            # or the algorithm stopped by itself before the cap
            or len(iterates) < self.n_iter_ref + 1,
            "ref_step": last["step"],
            "ref_rel_grad": last["rel_grad"],
            "ref_crit": last["crit"],
        }
        for row in self.rows:
            row.update(reference)
        self.k = 0

    def run(self, cb):
        # benchopt evaluates the current iterate at each call of cb
        for k in range(len(self.iterates)):
            self.k = k
            if not cb():
                break

    def get_result(self):
        return {"B": self.iterates[self.k], "row": self.rows[self.k]}


class PyRiemannAJD(AJDSolver):
    """AJD function of pyRiemann, with its ``callback`` argument.

    The callback comes from the branch ``feature/ajd-callback`` of the fork
    sylvchev/pyRiemann, not proposed upstream.
    """

    function = None  # jade, ajd_pham or uwedge of pyriemann.geometry.ajd
    # whether the replay reproduces the stopping rule of the function
    native_crit = True

    def trajectory(self, n_iter):
        func = type(self).function
        B0, _ = func(self.C, eps=0, n_iter_max=0)  # the initialization
        iterates, crits = [B0], [np.nan]

        class FixedPoint(Exception):
            pass

        def record(V, crit):
            iterates.append(V)
            crits.append(float(crit))
            if at_fixed_point(iterates):
                raise FixedPoint  # no need to run up to n_iter

        try:
            func(self.C, eps=0, n_iter_max=n_iter, callback=record)
        except FixedPoint:
            pass
        if not self.native_crit:
            crits = [np.nan] * len(crits)
        return iterates, crits
