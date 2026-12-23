"""Data and provisional colours of the figures of the report.

Every figure takes the results of benchopt (one parquet file) and draws the
data of the custom plot of ``plots/`` that shows the same thing in benchopt's
HTML report:

    uv run python docs/report/figures/<figure>.py outputs/full-1073400/full.parquet
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # benchmark_utils

from benchopt.benchmark import Benchmark
from benchopt.plotting.short_labels import shorten_names
from benchopt.results import read_results
from house_style import palette

OUT = Path(__file__).parent

# provisional colours, Okabe-Ito, until Sylvain agrees on a palette.py
CRITERIA = palette(
    {
        "own criterion": ("#D55E00", "s"),
        "step": ("#E69F00", "^"),
        "corrected step": ("#009E73", "o"),
        "off-diagonal change": ("#CC79A7", "D"),
        "relative gradient": ("#0072B2", "v"),
    }
)
COLUMN = {
    "own criterion": "crit",
    "step": "step",
    "corrected step": "step_corrected",
    "off-diagonal change": "off_change",
    "relative gradient": "rel_grad",
}
ALGORITHMS = ["Jade", "Pham", "U-WEDGE", "qndiag", "qndiag ortho"]
FAMILIES = {  # grey and marker of the families of datasets
    "Simulated": ("notes", "o"),
    "BNCI2014_001 csp": ("ink", "s"),
    "BNCI2014_001 ajdc": ("axes", "^"),
}

_BENCHMARK = Benchmark(ROOT)


def results(path):
    """Results of benchopt as its custom plots receive them."""
    return shorten_names(read_results(path))


def plot(name):
    """The custom plot of ``plots/`` with this name."""
    classes = _BENCHMARK._get_plots_classes()
    return next(p for p in classes if p.name == name).get_instance()


def args():
    """Path of the results, the only argument of the figure scripts."""
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    return Path(sys.argv[1])
