from pyriemann.geometry.ajd import ajd_pham

from benchmark_utils.solver import PyRiemannAJD


class Solver(PyRiemannAJD):
    name = "Pham"
    function = ajd_pham
