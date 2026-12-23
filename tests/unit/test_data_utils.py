from pathlib import Path
from unittest.mock import Mock

import pytest

import data_utils
from perplexity_calculator import model


class TestDataUtils:
    def test_load_test_data_default_is_cwd_independent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)

        data = data_utils.load_test_data()

        assert len(data) > 0
        assert all("text" in item for item in data)

    def test_load_test_data_reads_custom_path(self, tmp_path: Path) -> None:
        sample = tmp_path / "sample.yaml"
        sample.write_text("- description: one\n  text: hello\n")

        data = data_utils.load_test_data(sample)

        assert data == [{"description": "one", "text": "hello"}]

    def test_get_test_texts_preserves_order(self) -> None:
        data = [{"text": "first"}, {"description": "d", "text": "second"}]

        assert data_utils.get_test_texts(data) == ["first", "second"]

    def test_run_batch_perplexity_calls_fn_for_each_text(self) -> None:
        from perplexity_calculator.perplexity import PerplexityResult

        ctx = model.ModelContext(model_path="/fake", tokenizer=Mock())
        scores = {
            "a": PerplexityResult(perplexity=1.5, token_count=2, mean_nll=0.4),
            "bb": PerplexityResult(perplexity=2.5, token_count=3, mean_nll=0.9),
        }

        results = data_utils.run_batch_perplexity(
            ctx,
            ["a", "bb"],
            lambda _ctx, text, *, bos=None: scores[text],
        )

        assert results == [scores["a"], scores["bb"]]
