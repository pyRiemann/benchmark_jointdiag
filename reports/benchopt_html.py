"""HTML report of benchopt on results, with the custom plots of ``plots/``.

The default curves of benchopt draw every measured column of every replayed
run: 1.3 GB of HTML and 8 minutes on the full grid, while the custom plots
fit in a few MB. ``benchopt plot --kind`` does not restrict the HTML report
(benchopt 1.11), so this script passes the plots to its renderer.

    uv run python -m reports.benchopt_html RESULTS.parquet

The page is written in ``outputs/``, next to benchopt's index.
"""

import argparse
from pathlib import Path

from benchopt.benchmark import Benchmark
from benchopt.plotting.generate_html import plot_benchmark_html

PLOTS = ["error_at_the_stop", "error_against_criterion", "jade(eps)"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    benchmark = Benchmark(Path(__file__).parents[1])
    plot_benchmark_html(
        args.results.absolute(), benchmark, {"plots": PLOTS}, display=False
    )


if __name__ == "__main__":
    main()
