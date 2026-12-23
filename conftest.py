from collections.abc import Generator

import pytest

import data_utils
from perplexity_calculator import model


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--model",
        action="store",
        default=model.DEFAULT_MODEL_ID,
        help="Hugging Face model ID for integration and benchmark runs.",
    )


@pytest.fixture(scope="session")
def loaded_model(
    request: pytest.FixtureRequest,
) -> Generator[tuple[model.ModelContext, str]]:
    """Fixture to load the model and tokenizer once for the entire test session."""
    model_id: str = request.config.getoption("--model")
    with model.load_model(model_id) as context:
        yield context, model_id


@pytest.fixture(
    params=data_utils.load_test_data(),
    ids=lambda x: x.get("description", "Unknown"),
)
def test_case(request: pytest.FixtureRequest) -> dict:
    """Fixture that provides one test case at a time from test_data.yaml."""
    return request.param
