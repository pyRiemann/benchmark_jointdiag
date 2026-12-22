"""Candidate stopping criteria of AJD algorithms and errors of an iterate.

A diagonalizer ``B`` acts on the matrices as ``D_i = B C_i B^T``; it is
defined up to the permutation and scaling of its rows, so iterates are
compared with the Amari distance.
"""

import numpy as np


def amari_distance(W, A):
    """Amari distance of ``W A`` to the permutation and scaling matrices.

    Parameters
    ----------
    W, A : ndarray, shape (n, n)
        Square matrices.

    Returns
    -------
    d : float
        The Amari distance, zero when ``W A`` is a permutation and scale
        matrix. It does not depend on the scaling of the rows of ``W``, and
        is quadratic in the error of ``W``.
    """
    P = np.abs(W @ A) ** 2
    P = P / P.max(axis=1, keepdims=True)  # rows of W defined up to scale

    def s(r):
        # entries but the largest of each row, over it: no cancellation
        rows = np.arange(len(r))
        i = np.argmax(r, axis=1)
        others = r.copy()
        others[rows, i] = 0
        return np.sum(others.sum(axis=1) / r[rows, i])

    return (s(P) + s(P.T)) / (2 * P.shape[0])


def _diagonalized(B, C):
    D = B @ C @ B.T
    return D, np.diagonal(D, axis1=1, axis2=2)


def relative_gradient(B, C):
    """Relative gradient norm of Pham's objective, divided by ``sqrt(n)``.

    The stopping criterion of qndiag, ``G = mean_i(D_i / diag(D_i)) - I``,
    zero at a stationary point of the log-likelihood, computed after
    scaling the rows of ``B`` to a unit mean of ``diag(D_i)``, so that it
    depends neither on the scale of the matrices nor on that of the rows.
    A candidate criterion for the algorithms that minimize this objective
    without constraint (Pham, qndiag); it does not vanish at the limit of
    the others.
    """
    _, diags = _diagonalized(B, C)
    B = B / np.sqrt(diags.mean(axis=0))[:, None]
    D, diags = _diagonalized(B, C)
    n = B.shape[0]
    G = np.mean(D / diags[:, :, None], axis=0) - np.eye(n)
    return np.linalg.norm(G) / np.sqrt(n)


def off_diag(B, C):
    """Off-diagonal energy of the ``D_i``, relative to their diagonal."""
    D, diags = _diagonalized(B, C)
    D = D / np.sqrt(diags[:, :, None] * diags[:, None, :])
    n = B.shape[0]
    return (np.sum(D**2) - np.sum(np.diagonal(D, axis1=1, axis2=2) ** 2)) / (
        len(C) * n * (n - 1)
    )


def corrected(step, step_prev):
    """Step corrected by its contraction: ``rho / (1 - rho) * step``.

    With ``rho = step / step_prev``, it is the remaining distance to the
    limit of a linearly converging sequence, infinite when the steps do not
    contract.
    """
    if step == 0:
        return 0.0
    rho = step / step_prev if step_prev > 0 else np.inf
    return rho / (1 - rho) * step if rho < 1 else np.inf


def trajectory_criteria(C, iterates, crits):
    """Criteria of each iterate of one run, its last iterate as reference.

    Parameters
    ----------
    C : ndarray, shape (n_matrices, n, n)
        The matrices to diagonalize.
    iterates : list of ndarray, shape (n, n)
        Diagonalizers ``B_0, ..., B_K`` of one run, ``B_K`` its limit.
    crits : list of float
        Stopping criterion of the algorithm at each iterate, NaN if none.

    Returns
    -------
    rows : list of dict
        For each iterate: ``crit``, the native criterion; ``step``, the
        Amari distance to the previous iterate; ``step_corrected``, the
        estimate of ``dist_ref`` from the contraction of the steps;
        ``rel_grad``; ``off_diag``; its relative change ``off_change``;
        and ``dist_ref``, the Amari distance to the limit.
    """
    B_ref_inv = np.linalg.inv(iterates[-1])
    rows, prev = [], None
    for B, crit in zip(iterates, crits, strict=True):
        off = off_diag(B, C)
        row = {
            "crit": crit,
            "rel_grad": relative_gradient(B, C),
            "off_diag": off,
            "dist_ref": amari_distance(B, B_ref_inv),
            "step": np.nan,
            "step_corrected": np.nan,
            "off_change": np.nan,
        }
        if prev is not None:
            row["step"] = amari_distance(B, np.linalg.inv(prev["B"]))
            change = abs(off - prev["off_diag"])
            row["off_change"] = (
                change / off if off > 0 else (np.inf if change else 0.0)
            )
            if np.isfinite(prev["step"]):
                # the Amari distance is quadratic in the error of B
                row["step_corrected"] = (
                    corrected(np.sqrt(row["step"]), np.sqrt(prev["step"])) ** 2
                )
        rows.append(row)
        prev = {**row, "B": B}
    return rows
