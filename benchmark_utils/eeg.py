"""Matrices of real EEG for AJD, cached outside the repository."""

import os
from pathlib import Path

import numpy as np
from pyriemann.estimation import CoSpectra
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.covariance import covariances
from pyriemann.geometry.mean import mean_riemann

CACHE_DIR = Path(
    os.environ.get(
        "BENCHMARK_JOINTDIAG_CACHE",
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "benchmark_jointdiag",
    )
)
FS = 250.0  # sampling frequency of BNCI2014_001, kept by the paradigm


def _epochs(subject):
    """Epochs of the motor imagery paradigm of MOABB, with their labels."""
    # read the local copies of MNE_DATA instead of downloading from NEMAR
    os.environ.setdefault("MOABB_DOWNLOAD_PROVIDER", "upstream")
    from moabb.datasets import BNCI2014_001  # dependency group eeg
    from moabb.paradigms import MotorImagery

    X, y, _ = MotorImagery(resample=FS).get_data(
        BNCI2014_001(), subjects=[subject]
    )
    return X, y


def bnci_matrices(subject, kind):
    """Matrices to diagonalize jointly, for a use case of pyRiemann.

    Parameters
    ----------
    subject : int
        Subject of BNCI2014_001, from 1 to 9.
    kind : {"csp", "ajdc"}
        "csp": Riemannian means of the covariances of the 4 classes, as
        ``CSP`` diagonalizes them. "ajdc": cospectra from 8 to 30 Hz,
        averaged over the epochs, trace-normalized and whitened by their
        mean, as ``AJDC`` diagonalizes them.

    Returns
    -------
    C : ndarray, shape (n_matrices, 22, 22)
    """
    path = CACHE_DIR / f"BNCI2014_001_{subject}_{kind}.npz"
    if path.exists():
        return np.load(path)["C"]
    X, y = _epochs(subject)
    if kind == "csp":
        cov = covariances(X)
        C = np.array([mean_riemann(cov[y == c]) for c in np.unique(y)])
    elif kind == "ajdc":
        cosp = CoSpectra(window=128, overlap=0.5, fmin=8, fmax=30, fs=FS)
        C = np.moveaxis(cosp.fit_transform(X).mean(axis=0), -1, 0)
        C /= np.trace(C, axis1=1, axis2=2)[:, None, None]
        W = invsqrtm(C.mean(axis=0))
        C = W @ C @ W
    else:
        raise ValueError(f"Unknown kind {kind}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, C=C)
    return C
