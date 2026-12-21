from benchopt import safe_import_context

with safe_import_context() as import_ctx:
    from pyriemann.geometry.ajd import ajd_pham

    from benchmark_utils.solver import PyRiemannAJD


class Solver(PyRiemannAJD):
    name = "Pham"
    function = ajd_pham
    n_iter_ref = 200  # second order: at machine precision long before
