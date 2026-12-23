from pyriemann.geometry.ajd import jade

from benchmark_utils.solver import PyRiemannAJD


class Solver(PyRiemannAJD):
    name = "Jade"
    function = jade
    ortho = True
    test_config = {"objective": {"ortho": True}}  # only orthogonal
    # jade tests the sines of a sweep before applying it and, with eps > 0,
    # skips the rotations below eps: its rule is measured by Jade-eps
    native_crit = False
