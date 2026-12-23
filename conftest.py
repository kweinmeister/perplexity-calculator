from collections.abc import Generator

import pytest

import data_utils
import model


@pytest.fixture(scope="session")
def loaded_model() -> Generator[tuple[model.ModelContext, str]]:
    """Fixture to load the model and tokenizer once for the entire test session."""
    model_id = model.DEFAULT_MODEL_ID
    with model.load_model(model_id) as context:
        yield context, model_id


@pytest.fixture(
    params=data_utils.load_test_data(),
    ids=lambda x: x.get("description", "Unknown"),
)
def test_case(request: pytest.FixtureRequest) -> dict:
    """Fixture that provides one test case at a time from test_data.yaml."""
    return request.param
