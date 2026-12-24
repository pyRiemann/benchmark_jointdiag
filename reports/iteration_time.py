"""Time of one iteration of the AJD functions of pyRiemann, for each size of
the problems of the benchmark, on one core.

    PYTHONPATH=<pyRiemann> uv run python -m reports.iteration_time CODE OUT

For each function and size ``(n_matrices, n)``, ``t(K)`` is the shortest of
5 calls with ``eps=0`` and ``n_iter_max=K`` on random SPD matrices: the
setup is ``t(0)`` and one iteration ``(t(K) - t(0)) / K``, with ``K`` such
that ``t(K)`` is about 0.2 s. The cost of an iteration depends on the size
only. Appends to the CSV file OUT one row per function and size, labelled
CODE, the version of pyRiemann that was timed.
"""

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"  # one core, before numpy is imported

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.datasets import make_matrices
from pyriemann.geometry.ajd import ajd_pham, jade, uwedge

# (n_matrices, n) of the simulated datasets, then of CSP and AJDC on EEG
SIZES = [(m, n) for m in (20, 100) for n in (5, 10, 20)] + [(4, 22), (11, 22)]
FUNCTIONS = {"jade": jade, "ajd_pham": ajd_pham, "uwedge": uwedge}


def duration(func, C, n_iter, repeat=5):
    """Shortest time of ``repeat`` calls of ``n_iter`` iterations."""
    best = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Convergence not reached
        for _ in range(repeat):
            start = time.perf_counter()
            func(C, eps=0, n_iter_max=n_iter)
            best = min(best, time.perf_counter() - start)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("code")
    parser.add_argument("out")
    args = parser.parse_args()
    rng = np.random.RandomState(42)
    rows = []
    for m, n in SIZES:
        C = make_matrices(m, n, "spd", rng)
        for name, func in FUNCTIONS.items():
            setup = duration(func, C, 0)
            k = max(5, round(0.2 * 5 / (duration(func, C, 5) - setup)))
            rows.append(
                {
                    "code": args.code,
                    "function": name,
                    "n_matrices": m,
                    "n": n,
                    "setup_s": setup,
                    "iteration_s": (duration(func, C, k) - setup) / k,
                }
            )
            print(rows[-1])
    out = Path(args.out)
    pd.DataFrame(rows).to_csv(
        out, mode="a", header=not out.exists(), index=False
    )


if __name__ == "__main__":
    main()
