import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from perplexity_calculator import model, perplexity

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedInputs:
    items: list[tuple[str | None, str]]
    is_batch: bool


def _strip_one_trailing_newline(text: str) -> str:
    """Remove at most one trailing LF or CRLF line ending."""
    return text.removesuffix("\n").removesuffix("\r")


def _read_input_text(raw_arg: str | None) -> str:
    """Return positional text verbatim or read stdin without one trailing newline."""
    if raw_arg is not None:
        return raw_arg
    logger.info("Reading text from stdin (Ctrl+D to finish)...")
    return _strip_one_trailing_newline(sys.stdin.read())


def _load_inputs(args: argparse.Namespace) -> LoadedInputs:
    """Load CLI inputs before model load."""
    if args.files:
        items: list[tuple[str | None, str]] = []
        for raw_path in args.files:
            content = _strip_one_trailing_newline(
                Path(raw_path).read_text(encoding="utf-8"),
            )
            if not content.strip():
                msg = f"Empty input file: {raw_path}"
                raise ValueError(msg)
            items.append((raw_path, content))
        return LoadedInputs(items=items, is_batch=True)

    if args.batch is not None:
        batch_text = Path(args.batch).read_text(encoding="utf-8")
        batch_items: list[tuple[str | None, str]] = [
            (f"{args.batch}:{line_no}", line)
            for line_no, raw_line in enumerate(batch_text.split("\n"), start=1)
            if (line := raw_line.removesuffix("\r")).strip()
        ]
        if not batch_items:
            msg = f"No non-empty lines found in batch file: {args.batch}"
            raise ValueError(msg)
        return LoadedInputs(items=batch_items, is_batch=True)

    text = _read_input_text(args.text)
    if not text.strip():
        msg = "Empty input text."
        raise ValueError(msg)
    return LoadedInputs(items=[(None, text)], is_batch=False)


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _result_to_dict(
    result: perplexity.PerplexityResult,
    *,
    source: str | None = None,
) -> dict[str, str | int | float | None]:
    payload: dict[str, str | int | float | None] = {}
    if source is not None:
        payload["source"] = source
    payload["perplexity"] = _finite_or_none(result.perplexity)
    payload["token_count"] = result.token_count
    payload["mean_nll"] = _finite_or_none(result.mean_nll)
    return payload


def _format_output(
    sources: list[str | None],
    results: list[perplexity.PerplexityResult],
    *,
    output_format: str,
    is_batch: bool,
) -> str:
    if output_format == "json":
        if is_batch:
            payload = [
                _result_to_dict(result, source=source)
                for source, result in zip(sources, results, strict=True)
            ]
        else:
            payload = _result_to_dict(results[0])
        return json.dumps(payload, allow_nan=False)

    if is_batch:
        return "\n".join(
            f"{source}\t{result.perplexity:.4f}"
            for source, result in zip(sources, results, strict=True)
        )
    return f"{results[0].perplexity:.4f}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perplexity-calc",
        description="Calculate perplexity of text using ONNX language models.",
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Input text to interpret. If not provided, reads from stdin.",
    )
    parser.add_argument(
        "--file",
        action="append",
        dest="files",
        metavar="PATH",
        help="Read input text from PATH (repeatable for batch scoring).",
    )
    parser.add_argument(
        "--batch",
        metavar="PATH",
        help="Read multiple inputs from PATH, one text per non-empty line.",
    )
    parser.add_argument(
        "--model",
        default=model.DEFAULT_MODEL_ID,
        help="Hugging Face model ID",
    )
    parser.add_argument(
        "--method",
        default="onnxruntime_optimized",
        choices=list(perplexity.METHODS),
        help="Calculation method",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        default="text",
        choices=("text", "json"),
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--bos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Force prepending (--bos) or stripping (--no-bos) a leading BOS token. "
            "Default uses tokenizer output as-is."
        ),
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.text is not None and (args.files or args.batch is not None):
        parser.error("Cannot combine positional text with --file or --batch.")
    if args.files and args.batch is not None:
        parser.error("Cannot combine --file with --batch.")

    try:
        loaded = _load_inputs(args)
    except (OSError, UnicodeDecodeError, ValueError) as e:
        logger.error("%s", e)
        sys.exit(1)

    score_fn = perplexity.METHODS[args.method]
    try:
        with model.load_model(args.model, backend=args.method) as context:
            if args.method == "onnxruntime_genai" and context.og_model is None:
                logger.error(
                    "Method 'onnxruntime_genai' requires an ONNX GenAI model, "
                    "but loading failed. Try '--method onnxruntime_optimized'.",
                )
                sys.exit(1)

            if args.bos is True:
                # Fail before scoring or emitting any batch output if BOS is missing.
                perplexity.require_bos_token_id(context)
            elif args.bos is False and context.bos_token_id is None:
                logger.warning(
                    "No BOS token ID is configured for this model/tokenizer; "
                    "--no-bos will leave tokenizer output unchanged.",
                )

            results: list[perplexity.PerplexityResult] = []
            for _source, text in loaded.items:
                logger.info(
                    "Calculating perplexity for %d chars using method: %s...",
                    len(text),
                    args.method,
                )
                results.append(score_fn(context, text, bos=args.bos))

            print(
                _format_output(
                    [source for source, _text in loaded.items],
                    results,
                    output_format=args.output_format,
                    is_batch=loaded.is_batch,
                ),
            )
    except ValueError as e:
        logger.error("%s", e)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)
    except Exception:
        logger.exception("Error")
        sys.exit(1)
