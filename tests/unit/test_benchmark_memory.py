from unittest.mock import Mock, patch

import pytest

import benchmark_memory
from perplexity_calculator import model


class TestBenchmarkMemory:
    def test_profile_batch_loads_only_selected_backend(self) -> None:
        fake_ctx = model.ModelContext(model_path="/fake", tokenizer=Mock())
        fake_calc = Mock(return_value=1.0)

        with (
            patch(
                "benchmark_memory.data_utils.load_test_data",
                return_value=[{"text": "hello"}],
            ),
            patch(
                "benchmark_memory.model.load_model",
                return_value=fake_ctx,
            ) as mock_load,
            patch.dict(
                benchmark_memory.perplexity.METHODS,
                {"onnxruntime_optimized": fake_calc},
            ),
        ):
            benchmark_memory.profile_batch(
                model_id="fake/model",
                method="onnxruntime_optimized",
            )

        mock_load.assert_called_once_with(
            "fake/model",
            backend="onnxruntime_optimized",
        )
        fake_calc.assert_called_once_with(fake_ctx, "hello")

    def test_profile_batch_raises_when_genai_missing(self) -> None:
        fake_ctx = model.ModelContext(
            model_path="/fake",
            tokenizer=Mock(),
            og_model=None,
        )

        with (
            patch(
                "benchmark_memory.data_utils.load_test_data",
                return_value=[{"text": "hello"}],
            ),
            patch(
                "benchmark_memory.model.load_model",
                return_value=fake_ctx,
            ),
            pytest.raises(RuntimeError, match="does not provide an ONNX GenAI model"),
        ):
            benchmark_memory.profile_batch(
                model_id="fake/model",
                method="onnxruntime_genai",
            )
