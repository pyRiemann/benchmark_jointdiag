Benchmark repository for Approximate Joint Diagonalization
==========================================================

|Build Status| |Python 3.12+|

`BenchOpt` is a package to simplify and make more transparent and
reproducible the comparisons of optimization algorithms.
This benchmark considers the approximate joint diagonalization (AJD)
of positive matrices. Given $m$ square symmetric positive matrices $X_i$,
it consists of solving the following problem:

$$
\\min_B \\frac{1}{2m} \\sum_{i=1}^m \\log | \\textrm{diag} (B X_i B^{\\top}) | - \\log | B X_i B^{\\top} |
$$

where | | stands for the matrix determinant and $\\textrm{diag}$ stands
for the operator that keeps only the diagonal elements of a matrix. Optionally,
the matrix $B$ can be enforced to be orthogonal.

This repository is a fork of
`benchopt/benchmark_jointdiag <https://github.com/benchopt/benchmark_jointdiag>`_,
maintained by pyRiemann to benchmark the stopping criteria and default
parameters of its AJD algorithms.

Install
-------

Dependencies are managed by `uv <https://docs.astral.sh/uv/>`_
(``pyproject.toml``, ``uv.lock``); ``benchopt install`` and its conda
environments are not needed.

.. code-block::

   $ git clone https://github.com/pyRiemann/benchmark_jointdiag
   $ cd benchmark_jointdiag
   $ uv sync

Run
---

``benchopt run`` uses the current environment by default, so run it through
``uv run``:

.. code-block::

   $ uv run benchopt run . --config configs/smoke.yml  # a few seconds
   $ uv run benchopt run .

benchopt caches the results of each solver, and the cache does not see a
change in ``benchmark_utils``: after one, add ``--no-cache``.

The full grid, ``configs/full.yml``, runs on a SLURM cluster as an array of
54 tasks, one per dataset (``slurm/tasks-full.txt``), whose results are merged
with ``benchopt merge``:

.. code-block::

   $ mkdir -p logs && sbatch --array=0-53%27 slurm/margaret-split.sbatch

Use ``benchopt run -h`` for more details about these options,
or visit https://benchopt.github.io/stable/user_guide/API_ref.html.

Tests: ``uv run pytest``, and the checks of benchopt,
``uv run benchopt test . --skip-install``.

For coding agents, ``uv run benchopt sync-skills`` installs the benchopt skill
of the installed version in ``.agents/skills`` (and ``.claude/skills``).

.. |Build Status| image:: https://github.com/pyRiemann/benchmark_jointdiag/actions/workflows/main.yml/badge.svg
   :target: https://github.com/pyRiemann/benchmark_jointdiag/actions
.. |Python 3.12+| image:: https://img.shields.io/badge/python-3.12%2B-blue
   :target: https://www.python.org/downloads/release/python-3120/
