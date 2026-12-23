from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from collections.abc import Callable

    from model import ModelContext

DEFAULT_TEST_DATA_PATH = Path(__file__).parent / "test_data.yaml"


def load_test_data(filepath: str | Path = DEFAULT_TEST_DATA_PATH) -> list[dict]:
    """Load test data from a YAML file."""
    with open(filepath) as f:
        return yaml.safe_load(f)


def get_test_texts(data: list[dict]) -> list[str]:
    """Extract texts from test data."""
    return [item["text"] for item in data]


def run_batch_perplexity(
    context: "ModelContext",
    texts: list[str],
    calc_fn: "Callable[[ModelContext, str], float]",
) -> list[float]:
    """Run perplexity calculation for a batch of texts."""
    return [calc_fn(context, text) for text in texts]
