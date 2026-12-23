"""Components loaded as benchopt loads them, see the using-benchopt skill."""

from pathlib import Path

import pytest
from benchopt.benchmark import Benchmark
from benchopt.utils.run_context import RunContext

BENCHMARK = Benchmark(Path(__file__).parents[1])


def get_class(kind, name):
    """Dataset or Solver class of the benchmark, by name."""
    classes = {
        "dataset": BENCHMARK.get_datasets,
        "solver": BENCHMARK.get_solvers,
    }[kind]()
    return next(c for c in classes if c.name.lower() == name.lower())


def get_data(name="Simulated", repetition=0, **params):
    """Data of a dataset, in a run context so that get_seed works."""
    dataset = get_class("dataset", name).get_instance(**params)
    with RunContext(dataset=dataset, repetition=repetition):
        return dataset.get_data()


@pytest.fixture
def objective_class():
    return BENCHMARK.get_benchmark_objective()
