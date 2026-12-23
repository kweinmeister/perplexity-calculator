from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from model import ModelContext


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


def _compute_nll_sum(
    logits: np.ndarray,
    targets: np.ndarray,
    chunk_size: int = 128,
) -> float:
    """Calculate sum of negative log-likelihoods in float64 to avoid overflow."""
    nll_sum = 0.0
    for start in range(0, len(targets), chunk_size):
        end = start + chunk_size
        chunk_logits = np.asarray(logits[start:end], dtype=np.float64)
        chunk_targets = targets[start:end]

        c = np.max(chunk_logits, axis=1, keepdims=True)
        lse = c[:, 0] + np.log(np.sum(np.exp(chunk_logits - c), axis=1))
        row_indices = np.arange(len(chunk_targets))
        target_logits = chunk_logits[row_indices, chunk_targets]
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
) -> PerplexityResult:
    """Score text using single-pass ONNX Runtime inference."""
    input_ids = _encode_input_ids(context, text, bos=bos)
    token_count = len(input_ids)
    if token_count < 2:
        return PerplexityResult.too_short(token_count)

    session = context.ort_session
    input_ids_int64 = input_ids.astype(np.int64)
    if len(input_ids_int64.shape) == 1:
        input_ids_int64 = np.expand_dims(input_ids_int64, axis=0)

    inputs = {
        "input_ids": input_ids_int64,
        "attention_mask": np.ones(input_ids_int64.shape, dtype=np.int64),
    }
    inputs.update(context.empty_past_key_values)

    outputs = session.run(None, inputs)
    logits = cast("np.ndarray", outputs[0])  # [1, SeqLen, Vocab]

    shift_logits = logits[0, :-1, :]  # [SeqLen-1, Vocab]
    targets = input_ids_int64[0, 1:]  # [SeqLen-1]

    mean_nll = _compute_nll_sum(shift_logits, targets) / len(targets)
    return PerplexityResult.from_mean_nll(mean_nll, token_count)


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

        inputs = {
            "input_ids": current_input_ids,
            "attention_mask": current_attention_mask,
        }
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


def calculate_perplexity_onnxruntime_genai(context: ModelContext, text: str) -> float:
    """Calculate perplexity sequentially using the ONNX Runtime GenAI API."""
    return score_onnxruntime_genai(context, text).perplexity


def calculate_perplexity_onnxruntime_optimized(
    context: ModelContext,
    text: str,
) -> float:
    """Calculate perplexity using single-pass ONNX Runtime inference."""
    return score_onnxruntime_optimized(context, text).perplexity


def calculate_perplexity_onnxruntime_baseline(
    context: ModelContext,
    text: str,
) -> float:
    """Calculate perplexity using sequential execution with manual KV caching."""
    return score_onnxruntime_baseline(context, text).perplexity


SCORERS: dict[str, Scorer] = {
    "onnxruntime_optimized": score_onnxruntime_optimized,
    "onnxruntime_genai": score_onnxruntime_genai,
    "onnxruntime_baseline": score_onnxruntime_baseline,
}

METHODS: dict[str, Callable[[ModelContext, str], float]] = {
    "onnxruntime_optimized": calculate_perplexity_onnxruntime_optimized,
    "onnxruntime_genai": calculate_perplexity_onnxruntime_genai,
    "onnxruntime_baseline": calculate_perplexity_onnxruntime_baseline,
}
