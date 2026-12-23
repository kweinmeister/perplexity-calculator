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
    "calc_fn",
    list(perplexity.METHODS.values()),
    ids=list(perplexity.METHODS.keys()),
)
def test_benchmark_perplexity(
    benchmark: Any,
    loaded_model: tuple[model.ModelContext, str],
    test_data: list[str],
    calc_fn: Callable[[model.ModelContext, str], float],
) -> None:
    """Benchmark the perplexity calculation on a batch of test examples."""
    context, model_id = loaded_model
    if (
        calc_fn is perplexity.calculate_perplexity_onnxruntime_genai
        and context.og_model is None
    ):
        pytest.skip(f"Model '{model_id}' does not provide an ONNX GenAI model")

    benchmark.extra_info["num_texts"] = len(test_data)
    benchmark.extra_info["total_chars"] = sum(len(text) for text in test_data)
    benchmark.extra_info["total_tokens"] = sum(
        len(context.tokenizer.encode(text)) for text in test_data
    )

    def run_batch() -> None:
        data_utils.run_batch_perplexity(context, test_data, calc_fn)

    benchmark(run_batch)
