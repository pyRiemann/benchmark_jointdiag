from benchopt import safe_import_context

with safe_import_context() as import_ctx:
    import numpy as np
    from scipy.linalg import expm

    from benchmark_utils.solver import AJDSolver, at_fixed_point


def loss_proxy(C, B):
    """Loss up to a constant."""
    D = B @ C @ B.T  # diagonalization with B
    n_matrices, _, _ = C.shape
    diagonals = np.diagonal(D, axis1=1, axis2=2)
    logdet = -np.linalg.slogdet(B)[1]
    obj = logdet + 0.5 * np.sum(np.log(diagonals)) / n_matrices
    return obj


class Solver(AJDSolver):
    name = "qndiag"
    ortho = None  # both problems

    references = [
        (
            "P. Ablin, J.F. Cardoso and A. Gramfort. Beyond Pham's algorithm "
            "for joint diagonalization. Proc. ESANN 2019. "
            "https://www.elen.ucl.ac.be/Proceedings/esann/esannpdf/es2019-119.pdf "
            "https://hal.archives-ouvertes.fr/hal-01936887v1 "
            "https://arxiv.org/abs/1811.11433"
        )
    ]

    def trajectory(self, n_iter):
        lambda_min = 1e-4
        n_ls_tries = 10

        C = self.C
        _, n_features, _ = C.shape

        def _linesearch(D, B, direction, current_loss):
            _, p, _ = D.shape
            step = 1.0
            for _ in range(n_ls_tries):
                if self.ortho_problem:
                    M = expm(step * direction)
                else:
                    M = np.eye(p) + step * direction
                new_B = np.dot(M, B)
                new_loss = loss_proxy(C, new_B)
                if new_loss < current_loss:
                    success = True
                    break
                step /= 2.0
            else:
                success = False
            return success, new_B, new_loss, step * direction

        # init B
        C_mean = np.mean(C, axis=0)
        d, p = np.linalg.eigh(C_mean)
        B = p.T / np.sqrt(d[:, None])

        if self.ortho_problem:
            Bu, _, Bv = np.linalg.svd(B)
            B = Bu @ Bv.T

        iterates, crits = [B], []
        obj = loss_proxy(C, B)

        for _ in range(n_iter):
            # Gradient
            D = B @ C @ B.T  # diagonalization with B
            diags = np.diagonal(D, axis1=1, axis2=2)
            G = np.average(D / diags[:, :, None], axis=0) - np.eye(n_features)

            if self.ortho_problem:
                G = G - G.T
            # criterion of the current iterate: its gradient norm, as the
            # package of qndiag (which stops when it is below tol)
            crits.append(np.linalg.norm(G) / np.sqrt(n_features))

            # Hessian coefficients
            h = np.average(diags[:, None, :] / diags[:, :, None], axis=0)

            if self.ortho_problem:
                det = h + h.T - 2
                det[det < lambda_min] = lambda_min  # Regularize
                direction = -G / det
            else:
                det = h * h.T - 1.0
                det[det < lambda_min] = lambda_min  # Regularize
                direction = -(G * h.T - G.T) / det

            _, B, obj, _ = _linesearch(D, B, direction, obj)
            iterates.append(B)
            if at_fixed_point(iterates):
                break

        return iterates, [*crits, np.nan]  # not computed for the last one
