from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from perplexity_calculator.model import ModelContext
    from perplexity_calculator.perplexity import PerplexityResult, Scorer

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
    score_fn: "Scorer",
) -> list["PerplexityResult"]:
    """Run perplexity scoring for a batch of texts."""
    return [score_fn(context, text) for text in texts]
