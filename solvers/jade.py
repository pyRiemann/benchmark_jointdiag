from benchopt import safe_import_context

with safe_import_context() as import_ctx:
    from pyriemann.geometry.ajd import jade

    from benchmark_utils.solver import PyRiemannAJD


class Solver(PyRiemannAJD):
    name = "Jade"
    function = jade
    ortho = True
