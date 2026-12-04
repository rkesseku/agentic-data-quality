import pytest

from agentic_dq.datasets import benchmark_suite, make_dataset
from agentic_dq.schema import Severity


@pytest.fixture(scope="session")
def suite():
    return benchmark_suite(seed=7, replicates=1, n_clean=1, n_rows=600)


@pytest.fixture(scope="session")
def high_dataset():
    return make_dataset("high_test", Severity.HIGH, seed=123, n_rows=800, n_issues=5)
