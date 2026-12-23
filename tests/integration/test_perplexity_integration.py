import logging
import os
from collections.abc import Callable

import pytest

import model
import perplexity

logger = logging.getLogger(__name__)


@pytest.mark.parametrize(
    ("method_name", "calc_fn"),
    list(perplexity.METHODS.items()),
)
def test_perplexity_functions(
    loaded_model: tuple[model.ModelContext, str],
    method_name: str,
    calc_fn: Callable[[model.ModelContext, str], float],
    test_case: dict,
) -> None:
    """Test that calculates perplexity and checks against expectations (if any).
    This creates a matrix of (calculation functions) x (test examples).
    """
    context, model_id = loaded_model
    description = test_case.get("description", "Unknown")
    text = test_case.get("text")
    assert text is not None, (
        f"Test case '{description}' is missing required 'text' field"
    )
    expected_dict = test_case.get("perplexity")

    if (
        calc_fn is perplexity.calculate_perplexity_onnxruntime_genai
        and context.og_model is None
    ):
        pytest.skip(f"Model '{model_id}' does not provide an ONNX GenAI model")

    actual = calc_fn(context, text)
    logger.info("Method: %s", method_name)
    logger.info("Example: %s", description)
    logger.info("Perplexity: %.4f", actual)

    assert isinstance(actual, float)

    if expected_dict and model_id in expected_dict:
        entry = expected_dict[model_id]

        expected = None
        if isinstance(entry, dict):
            found_file = False
            for filename, val in entry.items():
                candidate = os.path.join(context.model_path, filename)
                if os.path.exists(candidate):
                    expected = val
                    logger.info("Matched expectation for file: %s", filename)
                    found_file = True
                    break

            if not found_file:
                pytest.fail(
                    f"Could not find a matching model file for model_id '{model_id}' "
                    f"in {context.model_path} with expected files {list(entry.keys())}",
                )
        else:
            expected = entry

        if expected is not None:
            logger.info(
                "Consistency Check (%s): Actual=%.4f, Expected=%.4f",
                model_id,
                actual,
                expected,
            )
            assert actual == pytest.approx(expected, rel=5e-2)
        else:
            logger.warning(
                "Skipping consistency check: Could not match active model file "
                "to expected keys %s",
                list(entry.keys()),
            )
    else:
        logger.info(
            "Basic Validity Check: No model-specific expectation found for %s",
            model_id,
        )
        assert actual >= 1.0


def test_backends_agree(
    loaded_model: tuple[model.ModelContext, str],
    test_case: dict,
) -> None:
    """Verify all available backends produce closely matching perplexity scores."""
    context, _ = loaded_model
    text = test_case.get("text")
    assert text is not None

    optimized = perplexity.calculate_perplexity_onnxruntime_optimized(context, text)
    baseline = perplexity.calculate_perplexity_onnxruntime_baseline(context, text)
    assert optimized == pytest.approx(baseline, rel=1e-3)

    if context.og_model is not None:
        genai = perplexity.calculate_perplexity_onnxruntime_genai(context, text)
        assert genai == pytest.approx(optimized, rel=1e-3)


def test_structured_scoring_and_bos_control(
    loaded_model: tuple[model.ModelContext, str],
) -> None:
    """Verify structured results match METHODS and --bos affects 1-token scoring."""
    context, model_id = loaded_model
    sample = "Hello world! This is a short sentence."
    result = perplexity.score_onnxruntime_optimized(context, sample)
    ppl = perplexity.calculate_perplexity_onnxruntime_optimized(context, sample)
    assert result.perplexity == pytest.approx(ppl, rel=1e-6)
    assert result.token_count >= 2
    assert result.mean_nll > 0.0

    if model_id == model.DEFAULT_MODEL_ID:
        assert context.bos_token_id == 0
        without_bos = perplexity.score_onnxruntime_optimized(
            context,
            "Hello",
            bos=False,
        )
        with_bos = perplexity.score_onnxruntime_optimized(context, "Hello", bos=True)
        assert without_bos.token_count == 1
        assert without_bos.perplexity == float("inf")
        assert with_bos.token_count == 2
        assert with_bos.perplexity < float("inf")
        if context.og_model is not None:
            genai_bos = perplexity.score_onnxruntime_genai(context, "Hello", bos=True)
            assert genai_bos.perplexity == pytest.approx(with_bos.perplexity, rel=1e-3)
