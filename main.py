import argparse
import logging
import sys

import model
import perplexity

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


def _read_input_text(raw_arg: str | None) -> str:
    """Return positional text verbatim or read stdin without one trailing newline."""
    if raw_arg is not None:
        return raw_arg
    logger.info("Reading text from stdin (Ctrl+D to finish)...")
    return sys.stdin.read().removesuffix("\n").removesuffix("\r")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate perplexity of text using ONNX language models.",
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Input text to interpret. If not provided, reads from stdin.",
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

    args = parser.parse_args()
    text = _read_input_text(args.text)
    if not text.strip():
        logger.error("Empty input text.")
        sys.exit(1)

    calc_fn = perplexity.METHODS[args.method]
    try:
        with model.load_model(args.model, backend=args.method) as context:
            if args.method == "onnxruntime_genai" and context.og_model is None:
                logger.error(
                    "Method 'onnxruntime_genai' requires an ONNX GenAI model, "
                    "but loading failed. Try '--method onnxruntime_optimized'.",
                )
                sys.exit(1)

            logger.info(
                "Calculating perplexity for %d chars using method: %s...",
                len(text),
                args.method,
            )
            ppl = calc_fn(context, text)
            print(f"{ppl:.4f}")
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)
    except Exception:
        logger.exception("Error")
        sys.exit(1)


if __name__ == "__main__":
    main()
