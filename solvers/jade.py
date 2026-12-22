from benchopt import safe_import_context

with safe_import_context() as import_ctx:
    from pyriemann.geometry.ajd import jade

    from benchmark_utils.solver import PyRiemannAJD


class Solver(PyRiemannAJD):
    name = "Jade"
    function = jade
    ortho = True
    # jade tests the sines of a sweep before applying it and, with eps > 0,
    # skips the rotations below eps: its rule is measured by Jade-eps
    native_crit = False
