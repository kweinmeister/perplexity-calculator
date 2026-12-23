import sys
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from perplexity_calculator import perplexity
from perplexity_calculator.model import ModelContext


class TestMethodsRegistry:
    def test_exposes_all_backends(self) -> None:
        expected = {
            "onnxruntime_optimized": perplexity.score_onnxruntime_optimized,
            "onnxruntime_genai": perplexity.score_onnxruntime_genai,
            "onnxruntime_baseline": perplexity.score_onnxruntime_baseline,
        }
        assert expected == perplexity.METHODS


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
        session.get_inputs.return_value = []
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

    def test_extreme_and_128k_float16_logits_stay_finite(self) -> None:
        uniform = np.zeros((2, 128_000), dtype=np.float16)
        nll_u = perplexity._compute_nll_sum(uniform, np.zeros(2, dtype=np.int64))
        assert np.isfinite(nll_u)
        assert nll_u / 2 == pytest.approx(np.log(128_000), rel=1e-5)

        extreme = np.array(
            [[-1000.0, 0.0, 1000.0], [1000.0, -1000.0, 0.0]],
            dtype=np.float32,
        )
        nll_e = perplexity._compute_nll_sum(extreme, np.array([0, 0]))
        assert np.isfinite(nll_e)
        assert nll_e / 2 == pytest.approx(1000.0, rel=1e-5)

        peaked = np.full((2, 50_000), -100.0, dtype=np.float32)
        peaked[0, 10] = 100.0
        peaked[1, 20] = 100.0
        nll_p = perplexity._compute_nll_sum(peaked, np.array([0, 1]))
        assert np.isfinite(nll_p)
        assert nll_p / 2 == pytest.approx(200.0, rel=1e-5)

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
        result = perplexity.score_onnxruntime_genai(mock_context, "hi")
        assert result == perplexity.PerplexityResult(
            perplexity=float("inf"),
            token_count=1,
            mean_nll=float("inf"),
        )

    def test_missing_og_model_raises(self, mock_context: Mock) -> None:
        mock_context.og_model = None
        mock_context.tokenizer.encode.return_value = np.array([10, 20, 30])
        with pytest.raises(ValueError, match="ONNX GenAI model"):
            perplexity.score_onnxruntime_genai(mock_context, "hello")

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

        result = perplexity.score_onnxruntime_genai(
            mock_context,
            "prediction text",
        )

        expected_nll = float(np.log(1.0 + (vocab_size - 1) * np.exp(-10.0)))
        assert mock_context.tokenizer.encode.called
        assert mock_generator_params_cls.called
        assert mock_generator_cls.called
        assert mock_gen_instance.append_tokens.call_count == 2
        assert result.token_count == 3
        assert result.mean_nll == pytest.approx(expected_nll, rel=1e-5)
        assert result.perplexity == pytest.approx(np.exp(expected_nll), rel=1e-5)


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
        result = perplexity.score_onnxruntime_optimized(mock_context, "hi")
        assert result == perplexity.PerplexityResult(
            perplexity=float("inf"),
            token_count=1,
            mean_nll=float("inf"),
        )
        mock_context.ort_session.run.assert_not_called()

    def test_calculation_flow_and_session_inputs(self, mock_context: Mock) -> None:
        input_ids = np.array([10, 20, 30], dtype=np.int32)
        mock_context.tokenizer.encode.return_value = input_ids

        vocab_size = 50
        logits = np.zeros((1, 3, vocab_size), dtype=np.float32)
        logits[0, 0, 20] = 10.0
        logits[0, 1, 30] = 10.0

        mock_context.ort_session.run.return_value = [logits]

        result = perplexity.score_onnxruntime_optimized(mock_context, "foo")

        expected_nll = float(np.log(1.0 + (vocab_size - 1) * np.exp(-10.0)))
        assert result.token_count == 3
        assert result.mean_nll == pytest.approx(expected_nll, rel=1e-5)
        assert result.perplexity == pytest.approx(np.exp(expected_nll), rel=1e-5)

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

        result = perplexity.score_onnxruntime_optimized(mock_context, "foo")

        assert np.isfinite(result.perplexity)
        assert result.perplexity == pytest.approx(vocab_size, rel=1e-3)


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
        result = perplexity.score_onnxruntime_baseline(mock_context, "hi")
        assert result == perplexity.PerplexityResult(
            perplexity=float("inf"),
            token_count=1,
            mean_nll=float("inf"),
        )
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

        result = perplexity.score_onnxruntime_baseline(
            mock_context,
            "prediction text",
        )

        expected_nll = float(np.log(1.0 + (vocab_size - 1) * np.exp(-10.0)))
        assert result.token_count == 3
        assert result.mean_nll == pytest.approx(expected_nll, rel=1e-5)
        assert result.perplexity == pytest.approx(np.exp(expected_nll), rel=1e-5)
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

        result = perplexity.score_onnxruntime_baseline(mock_context, "abc")

        assert np.isfinite(result.perplexity)
        assert result.perplexity == pytest.approx(70_000, rel=1e-3)
        second_call_inputs = mock_context.ort_session.run.call_args_list[1].args[1]
        assert "past_key_values.present_block.key" in second_call_inputs
        assert "past_key_values.past_key_values_block.key" not in second_call_inputs


class TestPositionIdsSupport:
    @staticmethod
    def _make_pos_context(
        pos_dtype: np.dtype | None,
    ) -> Mock:
        ctx = Mock(spec=ModelContext)
        ctx.tokenizer = Mock()
        ctx.tokenizer.encode.return_value = np.array([10, 20, 30], dtype=np.int32)
        ctx.ort_session = Mock()
        ctx.empty_past_key_values = {}
        ctx.position_ids_dtype = pos_dtype
        ctx.max_context_length = None
        return ctx

    @pytest.mark.parametrize("expected_dtype", [np.int64, np.int32])
    def test_score_optimized_passes_position_ids_when_required(
        self,
        expected_dtype: type[np.integer],
    ) -> None:
        ctx = self._make_pos_context(np.dtype(expected_dtype))
        ctx.ort_session.run.return_value = [np.zeros((1, 3, 40), dtype=np.float32)]

        perplexity.score_onnxruntime_optimized(ctx, "abc")

        run_inputs = ctx.ort_session.run.call_args.args[1]
        assert "position_ids" in run_inputs
        assert run_inputs["position_ids"].dtype == expected_dtype
        np.testing.assert_array_equal(
            run_inputs["position_ids"],
            np.array([[0, 1, 2]], dtype=expected_dtype),
        )

    def test_score_optimized_omits_position_ids_when_not_required(self) -> None:
        ctx = self._make_pos_context(None)
        ctx.ort_session.run.return_value = [np.zeros((1, 3, 40), dtype=np.float32)]

        perplexity.score_onnxruntime_optimized(ctx, "abc")

        run_inputs = ctx.ort_session.run.call_args.args[1]
        assert "position_ids" not in run_inputs

    @pytest.mark.parametrize("expected_dtype", [np.int64, np.int32])
    def test_score_baseline_passes_step_position_ids_when_required(
        self,
        expected_dtype: type[np.integer],
    ) -> None:
        ctx = self._make_pos_context(np.dtype(expected_dtype))
        out0 = Mock()
        out0.name = "logits"
        ctx.ort_session.get_outputs.return_value = [out0]
        logits = np.zeros((1, 1, 40), dtype=np.float32)
        ctx.ort_session.run.side_effect = [[logits], [logits]]

        perplexity.score_onnxruntime_baseline(ctx, "abc")

        first = ctx.ort_session.run.call_args_list[0].args[1]
        second = ctx.ort_session.run.call_args_list[1].args[1]
        assert first["position_ids"].dtype == expected_dtype
        np.testing.assert_array_equal(
            first["position_ids"],
            np.array([[0]], dtype=expected_dtype),
        )
        np.testing.assert_array_equal(
            second["position_ids"],
            np.array([[1]], dtype=expected_dtype),
        )

    def test_score_baseline_omits_position_ids_when_not_required(self) -> None:
        ctx = self._make_pos_context(None)
        out0 = Mock()
        out0.name = "logits"
        ctx.ort_session.get_outputs.return_value = [out0]
        logits = np.zeros((1, 1, 40), dtype=np.float32)
        ctx.ort_session.run.side_effect = [[logits], [logits]]

        perplexity.score_onnxruntime_baseline(ctx, "abc")

        for call in ctx.ort_session.run.call_args_list:
            assert "position_ids" not in call.args[1]


class TestSlidingWindowScoring:
    @staticmethod
    def _make_context(
        tokens: list[int],
        vocab_size: int = 8,
        *,
        pos_dtype: np.dtype | None = None,
    ) -> tuple[Mock, list[int], list[np.ndarray | None]]:
        ctx = Mock(spec=ModelContext)
        ctx.tokenizer = Mock()
        ctx.tokenizer.encode.return_value = np.array(tokens, dtype=np.int32)
        ctx.ort_session = Mock()
        ctx.empty_past_key_values = {}
        ctx.position_ids_dtype = pos_dtype
        ctx.max_context_length = None
        seen_lengths: list[int] = []
        seen_pos: list[np.ndarray | None] = []

        def fake_run(
            _outputs: object,
            inputs: dict[str, np.ndarray],
        ) -> list[np.ndarray]:
            ids = inputs["input_ids"]
            seen_lengths.append(int(ids.shape[1]))
            seen_pos.append(inputs.get("position_ids"))
            # Deterministic logits that depend on token value so shifting breaks parity.
            logits = np.zeros((1, ids.shape[1], vocab_size), dtype=np.float32)
            for pos in range(ids.shape[1]):
                logits[0, pos, int(ids[0, pos]) % vocab_size] = 2.0
            return [logits]

        ctx.ort_session.run.side_effect = fake_run
        return ctx, seen_lengths, seen_pos

    @pytest.mark.parametrize("max_length", [6, 10])
    def test_matches_single_pass_at_or_within_max_length(
        self,
        max_length: int,
    ) -> None:
        tokens = [1, 2, 3, 4, 5, 6]
        ctx_full, calls_full, _ = self._make_context(tokens)
        ctx_win, calls_win, _ = self._make_context(tokens)

        res_full = perplexity.score_onnxruntime_optimized(ctx_full, "x")
        res_win = perplexity.score_onnxruntime_optimized(
            ctx_win,
            "x",
            max_length=max_length,
            stride=3,
        )

        assert res_win == res_full
        assert calls_full == [6]
        assert calls_win == [6]

    def test_scores_every_token_once_with_overlapping_windows_and_position_ids(
        self,
    ) -> None:
        tokens = [1, 2, 3, 4, 5, 6, 7]
        ctx, seen_lengths, seen_pos = self._make_context(
            tokens,
            pos_dtype=np.dtype(np.int32),
        )
        ctx.max_context_length = 4

        result = perplexity.score_onnxruntime_optimized(ctx, "x")

        # Windows: [0:4] (scores targets 1,2,3), [2:6] (4,5), [4:7] (6)
        assert seen_lengths == [4, 4, 3]
        assert result.token_count == 7
        for pos_arr, expected_len in zip(seen_pos, [4, 4, 3], strict=True):
            assert pos_arr is not None
            assert pos_arr.dtype == np.int32
            np.testing.assert_array_equal(
                pos_arr,
                np.arange(expected_len, dtype=np.int32)[None, :],
            )

        nll_sum = 0.0
        for i in range(1, 7):
            row = np.zeros(8, dtype=np.float32)
            row[tokens[i - 1] % 8] = 2.0
            nll_sum += perplexity._compute_nll_sum(
                row[None, :],
                np.array([tokens[i] % 8]),
            )
        expected_mean = nll_sum / 6
        assert result.mean_nll == pytest.approx(expected_mean, rel=1e-5)
        assert result.perplexity == pytest.approx(np.exp(expected_mean), rel=1e-5)

    def test_custom_stride_windows(self) -> None:
        tokens = [1, 2, 3, 4, 5, 6, 7]
        ctx, seen_lengths, _ = self._make_context(tokens)

        result = perplexity.score_onnxruntime_optimized(
            ctx,
            "x",
            max_length=5,
            stride=3,
        )

        # Windows: [0:5], [3:7]
        assert seen_lengths == [5, 4]
        assert result.token_count == 7

    def test_rejects_invalid_max_length_or_stride(self) -> None:
        ctx_short, _, _ = self._make_context([1])
        with pytest.raises(ValueError, match="max_length"):
            perplexity.score_onnxruntime_optimized(ctx_short, "x", max_length=1)
        with pytest.raises(ValueError, match="stride"):
            perplexity.score_onnxruntime_optimized(ctx_short, "x", stride=0)
        with pytest.raises(ValueError, match="stride"):
            perplexity.score_onnxruntime_optimized(
                ctx_short,
                "x",
                max_length=4,
                stride=4,
            )
        with pytest.raises(ValueError, match="stride"):
            perplexity.score_onnxruntime_optimized(
                ctx_short,
                "x",
                max_length=4,
                stride=5,
            )

    def test_optimized_and_baseline_feed_use_cache_branch(self) -> None:
        ctx_opt, _, _ = self._make_context([1, 2, 3])
        ctx_opt.has_use_cache_branch = True
        perplexity.score_onnxruntime_optimized(ctx_opt, "x")
        opt_inputs = ctx_opt.ort_session.run.call_args.args[1]
        np.testing.assert_array_equal(
            opt_inputs["use_cache_branch"],
            np.array([False], dtype=bool),
        )

        ctx_base = Mock(spec=ModelContext)
        ctx_base.tokenizer = Mock()
        ctx_base.tokenizer.encode.return_value = np.array([10, 20, 30], dtype=np.int32)
        ctx_base.bos_token_id = None
        ctx_base.position_ids_dtype = None
        ctx_base.has_use_cache_branch = True
        ctx_base.empty_past_key_values = {
            "past_key_values.0.key": np.zeros((1, 0), dtype=np.float32),
        }
        out0 = Mock()
        out0.name = "logits"
        out1 = Mock()
        out1.name = "present.0.key"
        ctx_base.ort_session = Mock()
        ctx_base.ort_session.get_outputs.return_value = [out0, out1]
        logits = np.zeros((1, 1, 50), dtype=np.float32)
        kv = np.ones((1, 1), dtype=np.float32)
        ctx_base.ort_session.run.side_effect = [[logits, kv], [logits, kv]]

        result = perplexity.score_onnxruntime_baseline(ctx_base, "x")
        assert np.isfinite(result.perplexity)
        first_inputs = ctx_base.ort_session.run.call_args_list[0].args[1]
        second_inputs = ctx_base.ort_session.run.call_args_list[1].args[1]
        np.testing.assert_array_equal(
            first_inputs["use_cache_branch"],
            np.array([False], dtype=bool),
        )
        np.testing.assert_array_equal(
            second_inputs["use_cache_branch"],
            np.array([True], dtype=bool),
        )

    def test_baseline_deep_layer_kv_cache_indices_do_not_collide(self) -> None:
        num_layers = 80
        ctx = Mock(spec=ModelContext)
        ctx.tokenizer = Mock()
        ctx.tokenizer.encode.return_value = np.array([1, 2, 3], dtype=np.int64)
        ctx.bos_token_id = None
        ctx.position_ids_dtype = None
        ctx.has_use_cache_branch = False
        ctx.empty_past_key_values = {
            f"past_key_values.{layer}.{kind}": np.zeros((1, 0), dtype=np.float32)
            for layer in range(num_layers)
            for kind in ("key", "value")
        }
        logits_meta = Mock()
        logits_meta.name = "logits"
        present_metas = []
        for layer in range(num_layers):
            for kind in ("key", "value"):
                meta = Mock()
                meta.name = f"present.{layer}.{kind}"
                present_metas.append(meta)
        ctx.ort_session = Mock()
        ctx.ort_session.get_outputs.return_value = [logits_meta, *present_metas]
        logits = np.zeros((1, 1, 10), dtype=np.float32)
        step1_kv = [
            np.full((1, 1), float(idx + 1), dtype=np.float32)
            for idx in range(num_layers * 2)
        ]
        step2_kv = [np.zeros((1, 2), dtype=np.float32)] * (num_layers * 2)
        ctx.ort_session.run.side_effect = [[logits, *step1_kv], [logits, *step2_kv]]

        result = perplexity.score_onnxruntime_baseline(ctx, "abc")
        assert np.isfinite(result.perplexity)
        second_inputs = ctx.ort_session.run.call_args_list[1].args[1]
        for idx, (layer, kind) in enumerate(
            (layer, kind) for layer in range(num_layers) for kind in ("key", "value")
        ):
            assert second_inputs[f"past_key_values.{layer}.{kind}"][0, 0] == float(
                idx + 1,
            )
