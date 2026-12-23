from pyriemann.geometry.ajd import uwedge

from benchmark_utils.solver import PyRiemannAJD


class Solver(PyRiemannAJD):
    name = "U-WEDGE"
    function = uwedge
