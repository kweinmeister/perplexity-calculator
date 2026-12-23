import gc
import logging
import os
from dataclasses import dataclass

import pytest

import data_utils
from perplexity_calculator import model, perplexity

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IntegrationResults:
    model_id: str
    model_path: str | None
    results_by_method: dict[
        str, dict[str, perplexity.PerplexityResult | Exception] | None
    ]


def _error_map(
    cases: list[dict],
    exc: Exception,
) -> dict[str, perplexity.PerplexityResult | Exception]:
    """Map every case description to the captured backend initialization error."""
    return {case.get("description", str(idx)): exc for idx, case in enumerate(cases)}


def _score_cases(
    context: model.ModelContext,
    cases: list[dict],
    method_name: str,
) -> dict[str, perplexity.PerplexityResult | Exception]:
    """Score all test cases with the named method, isolating per-case failures."""
    score_fn = perplexity.METHODS[method_name]
    results: dict[str, perplexity.PerplexityResult | Exception] = {}
    for idx, case in enumerate(cases):
        key = case.get("description", str(idx))
        try:
            results[key] = score_fn(context, case["text"])
        except Exception as exc:
            results[key] = exc
    return results


@pytest.fixture(scope="session")
def integration_results(
    request: pytest.FixtureRequest,
) -> IntegrationResults:
    """Evaluate ORT and GenAI backends sequentially to avoid holding both in RAM."""
    model_id: str = request.config.getoption("--model")
    cases = data_utils.load_test_data()
    results_by_method: dict[
        str,
        dict[str, perplexity.PerplexityResult | Exception] | None,
    ] = {}
    model_path: str | None = None

    try:
        with model.load_model(model_id, backend="onnxruntime_optimized") as context:
            model_path = context.model_path
            for method_name in ("onnxruntime_optimized", "onnxruntime_baseline"):
                results_by_method[method_name] = _score_cases(
                    context,
                    cases,
                    method_name,
                )
    except Exception as exc:
        err_map = _error_map(cases, exc)
        results_by_method["onnxruntime_optimized"] = err_map
        results_by_method["onnxruntime_baseline"] = err_map
    gc.collect()

    try:
        with model.load_model(model_id, backend="onnxruntime_genai") as context:
            if model_path is None:
                model_path = context.model_path
            if context.og_model is None:
                results_by_method["onnxruntime_genai"] = None
            else:
                results_by_method["onnxruntime_genai"] = _score_cases(
                    context,
                    cases,
                    "onnxruntime_genai",
                )
    except Exception as exc:
        results_by_method["onnxruntime_genai"] = _error_map(cases, exc)
    gc.collect()

    return IntegrationResults(
        model_id=model_id,
        model_path=model_path,
        results_by_method=results_by_method,
    )


@pytest.mark.parametrize("method_name", list(perplexity.METHODS))
def test_perplexity_functions(
    integration_results: IntegrationResults,
    method_name: str,
    test_case: dict,
) -> None:
    """Test that calculates perplexity and checks against expectations (if any).
    This creates a matrix of (calculation functions) x (test examples).
    """
    model_id = integration_results.model_id
    description = test_case.get("description", "Unknown")
    text = test_case.get("text")
    assert text is not None, (
        f"Test case '{description}' is missing required 'text' field"
    )
    expected_dict = test_case.get("perplexity")

    method_results = integration_results.results_by_method[method_name]
    if method_results is None:
        pytest.skip(f"Model '{model_id}' does not provide an ONNX GenAI model")

    result = method_results[description]
    if isinstance(result, Exception):
        raise result
    actual = result.perplexity
    logger.info("Method: %s", method_name)
    logger.info("Example: %s", description)
    logger.info("Perplexity: %.4f (tokens=%d)", actual, result.token_count)

    assert isinstance(result, perplexity.PerplexityResult)
    assert isinstance(actual, float)

    if expected_dict and model_id in expected_dict:
        entry = expected_dict[model_id]

        expected = None
        if isinstance(entry, dict):
            assert integration_results.model_path is not None
            found_file = False
            for filename, val in entry.items():
                candidate = os.path.join(integration_results.model_path, filename)
                if os.path.exists(candidate):
                    expected = val
                    logger.info("Matched expectation for file: %s", filename)
                    found_file = True
                    break

            if not found_file:
                pytest.fail(
                    f"Could not find a matching model file for model_id '{model_id}' "
                    f"in {integration_results.model_path} with expected files "
                    f"{list(entry.keys())}",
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
    integration_results: IntegrationResults,
    test_case: dict,
) -> None:
    """Verify all available backends produce closely matching perplexity scores."""
    description = test_case.get("description", "Unknown")
    assert test_case.get("text") is not None

    optimized_results = integration_results.results_by_method["onnxruntime_optimized"]
    baseline_results = integration_results.results_by_method["onnxruntime_baseline"]
    assert optimized_results is not None
    assert baseline_results is not None

    optimized = optimized_results[description]
    baseline = baseline_results[description]
    if isinstance(optimized, Exception):
        raise optimized
    if isinstance(baseline, Exception):
        raise baseline
    assert optimized.perplexity == pytest.approx(baseline.perplexity, rel=1e-3)
    assert optimized.token_count == baseline.token_count

    genai_results = integration_results.results_by_method["onnxruntime_genai"]
    if genai_results is not None:
        genai = genai_results[description]
        if isinstance(genai, Exception):
            raise genai
        assert genai.perplexity == pytest.approx(optimized.perplexity, rel=1e-3)
        assert genai.token_count == optimized.token_count


def test_bos_control(
    request: pytest.FixtureRequest,
) -> None:
    """Verify --bos prepends BOS and enables 1-token scoring on SmolLM2."""
    model_id: str = request.config.getoption("--model")
    if model_id != model.DEFAULT_MODEL_ID:
        pytest.skip(f"BOS expectation is specific to {model.DEFAULT_MODEL_ID}")

    with model.load_model(model_id, backend="onnxruntime_optimized") as context:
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
    gc.collect()

    with model.load_model(model_id, backend="onnxruntime_genai") as context:
        if context.og_model is not None:
            genai_bos = perplexity.score_onnxruntime_genai(context, "Hello", bos=True)
            assert genai_bos.perplexity == pytest.approx(with_bos.perplexity, rel=1e-3)
