from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

if TYPE_CHECKING:
    from perplexity_calculator.model import ModelContext


@dataclass(frozen=True)
class PerplexityResult:
    """Structured perplexity scoring result for a single input.

    ``token_count`` is the total number of input tokens (including any leading
    BOS token); ``mean_nll`` is averaged over the ``token_count - 1`` scored
    prediction steps.
    """

    perplexity: float
    token_count: int
    mean_nll: float

    @classmethod
    def too_short(cls, token_count: int) -> PerplexityResult:
        """Return an undefined result when fewer than two tokens are present."""
        return cls(
            perplexity=float("inf"),
            token_count=token_count,
            mean_nll=float("inf"),
        )

    @classmethod
    def from_mean_nll(cls, mean_nll: float, token_count: int) -> PerplexityResult:
        """Build a result from a computed mean negative log-likelihood."""
        return cls(
            perplexity=float(np.exp(mean_nll)),
            token_count=token_count,
            mean_nll=mean_nll,
        )


class Scorer(Protocol):
    def __call__(
        self,
        context: ModelContext,
        text: str,
        /,
        *,
        bos: bool | None = None,
    ) -> PerplexityResult: ...


def require_bos_token_id(context: ModelContext) -> int:
    """Return the model's resolved BOS token ID or raise ValueError if absent."""
    bos_id = context.bos_token_id
    if bos_id is not None and bos_id >= 0:
        return bos_id
    msg = (
        "Cannot prepend BOS token: no BOS token ID is configured for this "
        "model/tokenizer."
    )
    raise ValueError(msg)


def _encode_input_ids(
    context: ModelContext,
    text: str,
    *,
    bos: bool | None = None,
) -> np.ndarray:
    """Encode text and optionally force-prepend (True) or strip (False) BOS."""
    input_ids = np.asarray(context.tokenizer.encode(text))
    if bos is True:
        bos_id = require_bos_token_id(context)
        if len(input_ids) == 0 or int(input_ids[0]) != bos_id:
            dtype = input_ids.dtype if len(input_ids) > 0 else np.int32
            return np.concatenate([np.array([bos_id], dtype=dtype), input_ids])
    elif bos is False:
        bos_id = context.bos_token_id
        if (
            bos_id is not None
            and bos_id >= 0
            and len(input_ids) > 0
            and int(input_ids[0]) == bos_id
        ):
            return input_ids[1:]
    return input_ids


def _get_position_ids_dtype(context: ModelContext) -> np.dtype | None:
    raw = getattr(context, "position_ids_dtype", None)
    return raw if isinstance(raw, np.dtype) else None


def _has_use_cache_branch(context: ModelContext) -> bool:
    raw = getattr(context, "has_use_cache_branch", False)
    return raw if isinstance(raw, bool) else False


def _get_max_context_length(context: ModelContext) -> int | None:
    raw = getattr(context, "max_context_length", None)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return None


def _compute_nll_sum(
    logits: np.ndarray,
    targets: np.ndarray,
    chunk_size: int = 128,
) -> float:
    """Calculate sum of negative log-likelihoods using float32 chunks.

    Computes per-chunk log-sum-exp in float32 (avoiding float16 large-vocab
    overflow while running faster and using half the chunk memory of float64)
    and accumulates the running sum in Python float (float64).
    """
    nll_sum = 0.0
    for start in range(0, len(targets), chunk_size):
        end = start + chunk_size
        chunk_logits = np.asarray(logits[start:end], dtype=np.float32)
        chunk_targets = targets[start:end]

        c = np.max(chunk_logits, axis=1, keepdims=True)
        # Keep the 1D reduction in float64 to avoid precision loss near log(1 + eps)
        # while running the large [chunk, vocab] exp in float32.
        sum_exp = np.sum(np.exp(chunk_logits - c), axis=1, dtype=np.float64)
        lse = c[:, 0].astype(np.float64) + np.log(sum_exp)
        row_indices = np.arange(len(chunk_targets))
        target_logits = chunk_logits[row_indices, chunk_targets].astype(np.float64)
        nll_sum += float(np.sum(lse - target_logits))

    return nll_sum


def _process_logits_chunk(
    logits_list: list[np.ndarray],
    targets_list: list[int],
) -> tuple[float, int]:
    """Calculate NLL sum and count for a chunk of logits and targets."""
    chunk_logits = np.stack(logits_list)
    chunk_targets = np.array(targets_list)

    return _compute_nll_sum(chunk_logits, chunk_targets), len(chunk_targets)


def score_onnxruntime_genai(
    context: ModelContext,
    text: str,
    *,
    bos: bool | None = None,
) -> PerplexityResult:
    """Score text sequentially using the ONNX Runtime GenAI API."""
    model = context.og_model
    if model is None:
        msg = "ONNX GenAI model is not loaded."
        raise ValueError(msg)

    import onnxruntime_genai as og

    input_ids = _encode_input_ids(context, text, bos=bos)
    token_count = len(input_ids)
    if token_count < 2:
        return PerplexityResult.too_short(token_count)

    generator = og.Generator(model, og.GeneratorParams(model))

    input_ids_int32 = (
        input_ids.astype(np.int32) if input_ids.dtype != np.int32 else input_ids
    )

    logits_list = []
    targets_list = []
    append_tokens = generator.append_tokens
    get_logits = generator.get_logits

    nll_sum = 0.0
    count = 0
    chunk_size = 128

    for i in range(len(input_ids_int32) - 1):
        append_tokens(input_ids_int32[i : i + 1])
        logits_list.append(get_logits()[0, 0, :])
        targets_list.append(int(input_ids_int32[i + 1]))

        if len(logits_list) >= chunk_size:
            chunk_nll_sum, chunk_count = _process_logits_chunk(
                logits_list,
                targets_list,
            )
            nll_sum += chunk_nll_sum
            count += chunk_count

            logits_list = []
            targets_list = []

    if logits_list:
        chunk_nll_sum, chunk_count = _process_logits_chunk(logits_list, targets_list)
        nll_sum += chunk_nll_sum
        count += chunk_count

    return PerplexityResult.from_mean_nll(nll_sum / count, token_count)


def score_onnxruntime_optimized(
    context: ModelContext,
    text: str,
    *,
    bos: bool | None = None,
    max_length: int | None = None,
    stride: int | None = None,
) -> PerplexityResult:
    """Score text using single-pass ONNX Runtime inference.

    Falls back to strided overlapping sliding windows when ``token_count``
    exceeds ``max_length`` (or ``context.max_context_length``).
    """
    effective_max_length = (
        max_length if max_length is not None else _get_max_context_length(context)
    )
    if effective_max_length is not None and effective_max_length < 2:
        msg = f"max_length must be >= 2, got {effective_max_length}."
        raise ValueError(msg)

    if stride is not None and stride < 1:
        msg = f"stride must be >= 1, got {stride}."
        raise ValueError(msg)

    effective_stride: int | None = None
    if effective_max_length is not None:
        effective_stride = (
            stride if stride is not None else max(1, effective_max_length // 2)
        )
        if effective_stride >= effective_max_length:
            msg = (
                f"stride ({effective_stride}) must be < "
                f"max_length ({effective_max_length}) to avoid skipping tokens."
            )
            raise ValueError(msg)

    input_ids = _encode_input_ids(context, text, bos=bos)
    token_count = len(input_ids)
    if token_count < 2:
        return PerplexityResult.too_short(token_count)

    session = context.ort_session
    pos_dtype = _get_position_ids_dtype(context)
    use_cache_branch = _has_use_cache_branch(context)
    empty_kv = context.empty_past_key_values
    input_ids_int64 = input_ids.astype(np.int64)

    def run_window(window_tokens: np.ndarray) -> np.ndarray:
        window_ids = window_tokens[None, :]
        inputs: dict[str, np.ndarray] = {
            "input_ids": window_ids,
            "attention_mask": np.ones(window_ids.shape, dtype=np.int64),
        }
        if pos_dtype is not None:
            inputs["position_ids"] = np.arange(len(window_tokens), dtype=pos_dtype)[
                None, :
            ]
        if use_cache_branch:
            inputs["use_cache_branch"] = np.array([False], dtype=bool)
        inputs.update(empty_kv)
        return cast("np.ndarray", session.run(None, inputs)[0])[0]

    if effective_max_length is None or token_count <= effective_max_length:
        logits = run_window(input_ids_int64)
        mean_nll = _compute_nll_sum(logits[:-1, :], input_ids_int64[1:]) / (
            token_count - 1
        )
        return PerplexityResult.from_mean_nll(mean_nll, token_count)

    assert effective_stride is not None
    nll_sum = 0.0
    scored = 0
    prev_end = 0
    for begin in range(0, token_count, effective_stride):
        end = min(begin + effective_max_length, token_count)
        logits = run_window(input_ids_int64[begin:end])

        target_start = max(prev_end, begin + 1)
        if target_start < end:
            logit_start = target_start - begin - 1
            logit_end = end - begin - 1
            targets = input_ids_int64[target_start:end]
            nll_sum += _compute_nll_sum(logits[logit_start:logit_end, :], targets)
            scored += len(targets)
        prev_end = end
        if end == token_count:
            break

    return PerplexityResult.from_mean_nll(nll_sum / scored, token_count)


def score_onnxruntime_baseline(
    context: ModelContext,
    text: str,
    *,
    bos: bool | None = None,
) -> PerplexityResult:
    """Score text using sequential execution with manual KV caching."""
    input_ids = _encode_input_ids(context, text, bos=bos)
    token_count = len(input_ids)
    if token_count < 2:
        return PerplexityResult.too_short(token_count)

    session = context.ort_session
    pos_dtype = _get_position_ids_dtype(context)
    use_cache_branch = _has_use_cache_branch(context)
    input_ids_int64 = input_ids.astype(np.int64)
    past_key_values = dict(context.empty_past_key_values)
    output_names = [o.name for o in session.get_outputs()]

    nll_sum = 0.0
    count = 0
    seq_len = len(input_ids_int64)

    for i in range(seq_len - 1):
        current_token = input_ids_int64[i]
        target_token = input_ids_int64[i + 1]

        current_input_ids = np.array([[current_token]], dtype=np.int64)
        current_attention_mask = np.ones((1, i + 1), dtype=np.int64)

        inputs: dict[str, np.ndarray] = {
            "input_ids": current_input_ids,
            "attention_mask": current_attention_mask,
        }
        if pos_dtype is not None:
            inputs["position_ids"] = np.array([[i]], dtype=pos_dtype)
        if use_cache_branch:
            inputs["use_cache_branch"] = np.array([i > 0], dtype=bool)
        inputs.update(past_key_values)

        outputs = session.run(None, inputs)
        logits = cast("np.ndarray", outputs[0])  # (1, 1, vocab_size)

        nll = _compute_nll_sum(logits[0, :, :], np.array([target_token]))
        nll_sum += nll
        count += 1

        present_values = outputs[1:]
        present_names = output_names[1:]

        for name, val in zip(present_names, present_values, strict=True):
            new_key = (
                f"past_key_values{name.removeprefix('present')}"
                if name.startswith("present")
                else name
            )
            past_key_values[new_key] = cast("np.ndarray", val)

    return PerplexityResult.from_mean_nll(nll_sum / count, token_count)


METHODS: dict[str, Scorer] = {
    "onnxruntime_optimized": score_onnxruntime_optimized,
    "onnxruntime_genai": score_onnxruntime_genai,
    "onnxruntime_baseline": score_onnxruntime_baseline,
}
