from collections.abc import Callable
from typing import Any

import pytest

import data_utils
import model
import perplexity


@pytest.fixture
def test_data() -> list[str]:
    """Fixture that provides the list of all test texts."""
    data = data_utils.load_test_data()
    return data_utils.get_test_texts(data)


@pytest.mark.parametrize(
    ("method_name", "calc_fn"),
    list(perplexity.METHODS.items()),
)
def test_benchmark_perplexity(
    benchmark: Any,
    loaded_model: tuple[model.ModelContext, str],
    test_data: list[str],
    method_name: str,
    calc_fn: Callable[[model.ModelContext, str], float],
) -> None:
    """Benchmark the perplexity calculation on a batch of test examples."""
    _ = method_name
    context, _ = loaded_model

    def run_batch() -> None:
        data_utils.run_batch_perplexity(context, test_data, calc_fn)

    benchmark(run_batch)
