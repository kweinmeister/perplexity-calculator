import sys
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

import perplexity
from model import ModelContext


class TestMethodsRegistry:
    def test_exposes_all_backends(self) -> None:
        expected = {
            "onnxruntime_optimized": (
                perplexity.calculate_perplexity_onnxruntime_optimized
            ),
            "onnxruntime_genai": perplexity.calculate_perplexity_onnxruntime_genai,
            "onnxruntime_baseline": (
                perplexity.calculate_perplexity_onnxruntime_baseline
            ),
        }
        assert expected == perplexity.METHODS

    def test_scorers_registry_matches_methods(self) -> None:
        expected = {
            "onnxruntime_optimized": perplexity.score_onnxruntime_optimized,
            "onnxruntime_genai": perplexity.score_onnxruntime_genai,
            "onnxruntime_baseline": perplexity.score_onnxruntime_baseline,
        }
        assert expected == perplexity.SCORERS
        assert list(perplexity.SCORERS) == list(perplexity.METHODS)


class TestBosTokenControl:
    def test_require_bos_token_id_returns_context_bos_id(self) -> None:
        ctx = ModelContext(model_path="/fake", tokenizer=Mock(), bos_token_id=0)
        assert perplexity.require_bos_token_id(ctx) == 0

    def test_require_bos_token_id_ignores_tokenizer_attr_when_context_is_none(
        self,
    ) -> None:
        tok = Mock()
        tok.bos_token_id = 0
        ctx = ModelContext(model_path="/fake", tokenizer=tok, bos_token_id=None)
        with pytest.raises(ValueError, match="no BOS token ID"):
            perplexity.require_bos_token_id(ctx)

        tok.encode.return_value = np.array([0, 5, 6], dtype=np.int32)
        ids = perplexity._encode_input_ids(ctx, "hello", bos=False)
        np.testing.assert_array_equal(ids, np.array([0, 5, 6], dtype=np.int32))

    def test_require_bos_token_id_raises_when_missing_or_negative(self) -> None:
        ctx_neg = ModelContext(model_path="/fake", tokenizer=Mock(), bos_token_id=-1)
        with pytest.raises(ValueError, match="no BOS token ID"):
            perplexity.require_bos_token_id(ctx_neg)

        ctx_none = ModelContext(model_path="/fake", tokenizer=Mock(), bos_token_id=None)
        with pytest.raises(ValueError, match="no BOS token ID"):
            perplexity.require_bos_token_id(ctx_none)

    def test_encode_input_ids_bos_true_prepends_without_doubling(self) -> None:
        tok = Mock()
        tok.encode.return_value = np.array([10, 20], dtype=np.int32)
        ctx = ModelContext(model_path="/fake", tokenizer=tok, bos_token_id=0)

        ids = perplexity._encode_input_ids(ctx, "hello", bos=True)
        np.testing.assert_array_equal(ids, np.array([0, 10, 20], dtype=np.int32))

        tok.encode.return_value = np.array([0, 10, 20], dtype=np.int32)
        ids_already = perplexity._encode_input_ids(ctx, "hello", bos=True)
        np.testing.assert_array_equal(
            ids_already, np.array([0, 10, 20], dtype=np.int32)
        )

    def test_encode_input_ids_bos_false_strips_leading_bos_only(self) -> None:
        tok = Mock()
        tok.encode.return_value = np.array([1, 10, 20], dtype=np.int32)
        ctx = ModelContext(model_path="/fake", tokenizer=tok, bos_token_id=1)

        ids = perplexity._encode_input_ids(ctx, "hello", bos=False)
        np.testing.assert_array_equal(ids, np.array([10, 20], dtype=np.int32))

        tok.encode.return_value = np.array([10, 20], dtype=np.int32)
        ids_no_bos = perplexity._encode_input_ids(ctx, "hello", bos=False)
        np.testing.assert_array_equal(ids_no_bos, np.array([10, 20], dtype=np.int32))

    def test_encode_input_ids_bos_false_noop_when_bos_unknown(self) -> None:
        tok = Mock()
        tok.encode.return_value = np.array([10, 20], dtype=np.int32)
        ctx = ModelContext(model_path="/fake", tokenizer=tok, bos_token_id=None)

        ids = perplexity._encode_input_ids(ctx, "hello", bos=False)
        np.testing.assert_array_equal(ids, np.array([10, 20], dtype=np.int32))

    def test_score_optimized_returns_structured_result_and_respects_bos(self) -> None:
        tok = Mock()
        tok.encode.return_value = np.array([20], dtype=np.int32)
        ctx = ModelContext(model_path="/fake", tokenizer=tok, bos_token_id=0)
        session = Mock()
        vocab_size = 50
        logits = np.zeros((1, 2, vocab_size), dtype=np.float32)
        logits[0, 0, 20] = 10.0
        session.run.return_value = [logits]
        ctx._ort_session = session
        ctx._empty_past_key_values = {}

        result = perplexity.score_onnxruntime_optimized(ctx, "hi", bos=True)

        expected_nll = float(np.log(1.0 + (vocab_size - 1) * np.exp(-10.0)))
        assert isinstance(result, perplexity.PerplexityResult)
        assert result.token_count == 2
        assert result.mean_nll == pytest.approx(expected_nll, rel=1e-5)
        assert result.perplexity == pytest.approx(np.exp(expected_nll), rel=1e-5)

        run_inputs = session.run.call_args.args[1]
        np.testing.assert_array_equal(
            run_inputs["input_ids"],
            np.array([[0, 20]], dtype=np.int64),
        )

    def test_score_optimized_short_input_returns_inf_result(self) -> None:
        tok = Mock()
        tok.encode.return_value = np.array([20], dtype=np.int32)
        ctx = ModelContext(model_path="/fake", tokenizer=tok)

        result = perplexity.score_onnxruntime_optimized(ctx, "hi")

        assert result == perplexity.PerplexityResult(
            perplexity=float("inf"),
            token_count=1,
            mean_nll=float("inf"),
        )


class TestProcessLogitsChunk:
    def test_basic_calculation(self) -> None:
        logits1 = np.array([0.0, 10.0, 0.0], dtype=np.float32)  # predicts index 1
        logits2 = np.array([0.0, 0.0, 10.0], dtype=np.float32)  # predicts index 2

        nll_sum, count = perplexity._process_logits_chunk(
            [logits1, logits2],
            [1, 2],
        )

        # Analytical NLL per row: log(exp(-10) + 1 + exp(-10)) = log(1 + 2*exp(-10))
        expected_nll = 2 * float(np.log(1.0 + 2.0 * np.exp(-10.0)))
        assert count == 2
        assert nll_sum == pytest.approx(expected_nll, rel=1e-5)

    def test_high_perplexity(self) -> None:
        logits1 = np.array([10.0, 0.0, 0.0], dtype=np.float32)
        nll_sum, count = perplexity._process_logits_chunk([logits1], [1])

        expected_nll = float(10.0 + np.log(1.0 + 2.0 * np.exp(-10.0)))
        assert count == 1
        assert nll_sum == pytest.approx(expected_nll, rel=1e-5)

    def test_float16_large_vocab_does_not_overflow(self) -> None:
        # 70,000 uniform float16 logits: sum(exp(0)) = 70,000 > float16 max (65,504)
        vocab_size = 70_000
        logits = np.zeros(vocab_size, dtype=np.float16)

        nll_sum, count = perplexity._process_logits_chunk([logits], [0])

        assert count == 1
        assert np.isfinite(nll_sum)
        assert nll_sum == pytest.approx(np.log(vocab_size), rel=1e-4)

    def test_does_not_mutate_global_sys_modules(self) -> None:
        assert not isinstance(sys.modules.get("onnxruntime_genai"), MagicMock)


class TestCalculatePerplexityGenAI:
    @pytest.fixture
    def mock_context(self) -> Mock:
        context = Mock(spec=ModelContext)
        context.tokenizer = Mock()
        context.og_model = Mock()
        return context

    def test_short_input(self, mock_context: Mock) -> None:
        mock_context.tokenizer.encode.return_value = np.array([123])  # Just one token
        result = perplexity.calculate_perplexity_onnxruntime_genai(mock_context, "hi")
        assert result == float("inf")

    def test_missing_og_model_raises(self, mock_context: Mock) -> None:
        mock_context.og_model = None
        mock_context.tokenizer.encode.return_value = np.array([10, 20, 30])
        with pytest.raises(ValueError, match="ONNX GenAI model"):
            perplexity.calculate_perplexity_onnxruntime_genai(mock_context, "hello")

    @patch("onnxruntime_genai.GeneratorParams")
    @patch("onnxruntime_genai.Generator")
    def test_calculation_flow(
        self,
        mock_generator_cls: Mock,
        mock_generator_params_cls: Mock,
        mock_context: Mock,
    ) -> None:
        input_ids = np.array([10, 20, 30], dtype=np.int32)
        mock_context.tokenizer.encode.return_value = input_ids

        mock_gen_instance = mock_generator_cls.return_value

        vocab_size = 50
        fake_logits_1 = np.zeros((1, 1, vocab_size), dtype=np.float32)
        fake_logits_1[0, 0, 20] = 10.0

        fake_logits_2 = np.zeros((1, 1, vocab_size), dtype=np.float32)
        fake_logits_2[0, 0, 30] = 10.0

        mock_gen_instance.get_logits.side_effect = [fake_logits_1, fake_logits_2]

        score = perplexity.calculate_perplexity_onnxruntime_genai(
            mock_context,
            "prediction text",
        )

        expected_nll = float(np.log(1.0 + (vocab_size - 1) * np.exp(-10.0)))
        assert mock_context.tokenizer.encode.called
        assert mock_generator_params_cls.called
        assert mock_generator_cls.called
        assert mock_gen_instance.append_tokens.call_count == 2
        assert score == pytest.approx(np.exp(expected_nll), rel=1e-5)


class TestCalculatePerplexityOptimized:
    @pytest.fixture
    def mock_context(self) -> Mock:
        context = Mock(spec=ModelContext)
        context.tokenizer = Mock()
        context.ort_session = Mock()
        context.empty_past_key_values = {}
        return context

    def test_short_input(self, mock_context: Mock) -> None:
        mock_context.tokenizer.encode.return_value = np.array([123])
        result = perplexity.calculate_perplexity_onnxruntime_optimized(
            mock_context,
            "hi",
        )
        assert result == float("inf")
        mock_context.ort_session.run.assert_not_called()

    def test_calculation_flow_and_session_inputs(self, mock_context: Mock) -> None:
        input_ids = np.array([10, 20, 30], dtype=np.int32)
        mock_context.tokenizer.encode.return_value = input_ids

        vocab_size = 50
        logits = np.zeros((1, 3, vocab_size), dtype=np.float32)
        logits[0, 0, 20] = 10.0
        logits[0, 1, 30] = 10.0

        mock_context.ort_session.run.return_value = [logits]

        score = perplexity.calculate_perplexity_onnxruntime_optimized(
            mock_context,
            "foo",
        )

        expected_nll = float(np.log(1.0 + (vocab_size - 1) * np.exp(-10.0)))
        assert score == pytest.approx(np.exp(expected_nll), rel=1e-5)

        run_inputs = mock_context.ort_session.run.call_args.args[1]
        np.testing.assert_array_equal(
            run_inputs["input_ids"],
            np.array([[10, 20, 30]], dtype=np.int64),
        )
        assert run_inputs["input_ids"].dtype == np.int64
        np.testing.assert_array_equal(
            run_inputs["attention_mask"],
            np.ones((1, 3), dtype=np.int64),
        )
        assert run_inputs["attention_mask"].dtype == np.int64

    def test_single_prediction_float16_does_not_overflow(
        self,
        mock_context: Mock,
    ) -> None:
        input_ids = np.array([10, 20], dtype=np.int64)
        mock_context.tokenizer.encode.return_value = input_ids

        vocab_size = 70_000
        logits = np.zeros((1, 2, vocab_size), dtype=np.float16)
        mock_context.ort_session.run.return_value = [logits]

        score = perplexity.calculate_perplexity_onnxruntime_optimized(
            mock_context,
            "foo",
        )

        assert np.isfinite(score)
        assert score == pytest.approx(vocab_size, rel=1e-3)


class TestCalculatePerplexityBaseline:
    @pytest.fixture
    def mock_context(self) -> Mock:
        context = Mock(spec=ModelContext)
        context.tokenizer = Mock()
        context.ort_session = Mock()
        context.empty_past_key_values = {
            "past_key_values.present_block.key": np.zeros((1, 0), dtype=np.float32)
        }
        return context

    def test_short_input(self, mock_context: Mock) -> None:
        mock_context.tokenizer.encode.return_value = np.array([123])
        result = perplexity.calculate_perplexity_onnxruntime_baseline(
            mock_context,
            "hi",
        )
        assert result == float("inf")
        mock_context.ort_session.run.assert_not_called()

    def test_calculation_flow_analytical_and_masks(self, mock_context: Mock) -> None:
        input_ids = np.array([10, 20, 30], dtype=np.int32)
        mock_context.tokenizer.encode.return_value = input_ids

        output_meta_0 = Mock()
        output_meta_0.name = "logits"
        output_meta_1 = Mock()
        output_meta_1.name = "present.present_block.key"
        mock_context.ort_session.get_outputs.return_value = [
            output_meta_0,
            output_meta_1,
        ]

        vocab_size = 50
        logits_1 = np.zeros((1, 1, vocab_size), dtype=np.float32)
        logits_1[0, 0, 20] = 10.0
        logits_2 = np.zeros((1, 1, vocab_size), dtype=np.float32)
        logits_2[0, 0, 30] = 10.0
        kv_1 = np.full((1, 1), 1.0, dtype=np.float32)
        kv_2 = np.full((1, 1), 2.0, dtype=np.float32)

        mock_context.ort_session.run.side_effect = [
            [logits_1, kv_1],
            [logits_2, kv_2],
        ]

        score = perplexity.calculate_perplexity_onnxruntime_baseline(
            mock_context,
            "prediction text",
        )

        expected_nll = float(np.log(1.0 + (vocab_size - 1) * np.exp(-10.0)))
        assert score == pytest.approx(np.exp(expected_nll), rel=1e-5)
        assert mock_context.ort_session.run.call_count == 2

        first_inputs = mock_context.ort_session.run.call_args_list[0].args[1]
        second_inputs = mock_context.ort_session.run.call_args_list[1].args[1]
        np.testing.assert_array_equal(
            first_inputs["input_ids"],
            np.array([[10]], dtype=np.int64),
        )
        np.testing.assert_array_equal(
            first_inputs["attention_mask"],
            np.ones((1, 1), dtype=np.int64),
        )
        np.testing.assert_array_equal(
            second_inputs["input_ids"],
            np.array([[20]], dtype=np.int64),
        )
        np.testing.assert_array_equal(
            second_inputs["attention_mask"],
            np.ones((1, 2), dtype=np.int64),
        )
        np.testing.assert_array_equal(
            second_inputs["past_key_values.present_block.key"],
            kv_1,
        )

    def test_kv_cache_key_only_replaces_prefix(self, mock_context: Mock) -> None:
        input_ids = np.array([1, 2, 3], dtype=np.int64)
        mock_context.tokenizer.encode.return_value = input_ids

        output_meta_0 = Mock()
        output_meta_0.name = "logits"
        output_meta_1 = Mock()
        output_meta_1.name = "present.present_block.key"
        mock_context.ort_session.get_outputs.return_value = [
            output_meta_0,
            output_meta_1,
        ]

        logits = np.zeros((1, 1, 70_000), dtype=np.float16)
        updated_kv = np.ones((1, 1), dtype=np.float32)
        mock_context.ort_session.run.side_effect = [
            [logits, updated_kv],
            [logits, updated_kv],
        ]

        score = perplexity.calculate_perplexity_onnxruntime_baseline(
            mock_context,
            "abc",
        )

        assert np.isfinite(score)
        assert score == pytest.approx(70_000, rel=1e-3)
        second_call_inputs = mock_context.ort_session.run.call_args_list[1].args[1]
        assert "past_key_values.present_block.key" in second_call_inputs
        assert "past_key_values.past_key_values_block.key" not in second_call_inputs
