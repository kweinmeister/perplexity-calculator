import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Callable
from typing import cast

import numpy as np  # Moved from TokenizerAdapter.encode
import onnxruntime_genai as og
import yaml
from huggingface_hub import snapshot_download

import model  # Import new model module
import perplexity

# Configure logging to write to stderr
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


_DEFAULT_ONNX_FILENAME = "model.onnx"
_STAGED_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "added_tokens.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "genai_config.json",
)


def _build_genai_config(config: dict) -> dict | None:
    """Build a minimal genai_config.json dict from a Hugging Face config.json."""
    required = (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "vocab_size",
        "model_type",
    )
    if any(config.get(key) is None for key in required):
        return None

    try:
        hidden_size = int(config["hidden_size"])
        num_attention_heads = int(config["num_attention_heads"])
        num_hidden_layers = int(config["num_hidden_layers"])
        vocab_size = int(config["vocab_size"])

        raw_kv_heads = config.get("num_key_value_heads")
        num_key_value_heads = int(
            num_attention_heads if raw_kv_heads is None else raw_kv_heads,
        )

        raw_head_dim = config.get("head_dim")
        if raw_head_dim is not None:
            head_size = int(raw_head_dim)
        elif num_attention_heads > 0 and hidden_size % num_attention_heads == 0:
            head_size = hidden_size // num_attention_heads
        else:
            return None

        raw_context_length = config.get("max_position_embeddings")
        context_length = int(2048 if raw_context_length is None else raw_context_length)
    except (TypeError, ValueError):
        return None

    if num_attention_heads <= 0 or num_key_value_heads <= 0 or head_size <= 0:
        return None

    raw_bos = config.get("bos_token_id")
    bos_token_id = 0 if raw_bos is None else raw_bos

    raw_eos = config.get("eos_token_id")
    if raw_eos is None or (isinstance(raw_eos, list) and not raw_eos):
        eos_token_id = 0
    else:
        eos_token_id = raw_eos

    pad_token_id = config.get("pad_token_id")
    if pad_token_id is None:
        pad_token_id = (
            eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
        )

    return {
        "model": {
            "bos_token_id": bos_token_id,
            "context_length": context_length,
            "decoder": {
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "provider_options": [],
                },
                "filename": _DEFAULT_ONNX_FILENAME,
                "head_size": head_size,
                "hidden_size": hidden_size,
                "inputs": {
                    "input_ids": "input_ids",
                    "attention_mask": "attention_mask",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "num_attention_heads": num_attention_heads,
                "num_hidden_layers": num_hidden_layers,
                "num_key_value_heads": num_key_value_heads,
            },
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
            "type": config["model_type"],
            "vocab_size": vocab_size,
        },
        "search": {
            "diversity_penalty": 0.0,
            "do_sample": False,
            "early_stopping": True,
            "length_penalty": 1.0,
            "max_length": context_length,
            "min_length": 0,
            "no_repeat_ngram_size": 0,
            "num_beams": 1,
            "num_return_sequences": 1,
            "past_present_share_buffer": False,
            "repetition_penalty": 1.0,
            "temperature": 1.0,
            "top_k": 1,
            "top_p": 1.0,
        },
    }


def _link_or_copy(src: str, dst: str) -> None:
    """Hardlink a resolved file path into dst (copying across filesystems).

    Resolving symlinks keeps model.onnx and external data files inside the
    same directory so onnxruntime-genai's external-data validation succeeds
    with Hugging Face's content-addressed blob cache.
    """
    real_src = os.path.realpath(src)
    try:
        os.link(real_src, dst)
    except OSError:
        shutil.copy2(real_src, dst)


def _stage_file(src: str, dst: str) -> bool:
    """Stage src at dst if src is a file and dst does not yet exist."""
    if not (os.path.isfile(src) and not os.path.exists(dst)):
        return False
    _link_or_copy(src, dst)
    return True


def _read_genai_onnx_filename(model_dir: str) -> str:
    """Read decoder.filename from genai_config.json if present."""
    config_path = os.path.join(model_dir, "genai_config.json")
    if not os.path.exists(config_path):
        return _DEFAULT_ONNX_FILENAME
    try:
        with open(config_path) as f:
            data = json.load(f)
        filename = data.get("model", {}).get("decoder", {}).get("filename")
        return str(filename) if filename else _DEFAULT_ONNX_FILENAME
    except (OSError, json.JSONDecodeError):
        return _DEFAULT_ONNX_FILENAME


def _stage_genai_model_dir(
    repo_root: str,
    model_dir: str,
    *,
    genai_config: dict | None = None,
) -> tempfile.TemporaryDirectory[str] | None:
    """Stage model and tokenizer files into one directory using hardlinks/copies.

    When genai_config is provided, writes it into the staged directory instead
    of linking an existing one. Only the target ONNX file and its external-data
    shards (both ``_data`` and ``.data`` suffixes) are staged, preserving any
    relative subdirectory in ``decoder.filename``.
    """
    filename = _read_genai_onnx_filename(model_dir)
    onnx_path = os.path.join(model_dir, filename)
    if not os.path.isfile(onnx_path):
        if genai_config is not None:
            logger.warning(
                "Cannot synthesize genai_config.json: '%s' not found in %s.",
                filename,
                model_dir,
            )
        return None

    rel_dir, base_name = os.path.split(filename)
    onnx_src_dir = os.path.join(model_dir, rel_dir)
    shard_prefixes = (f"{base_name}_", f"{base_name}.")

    temp_dir = tempfile.TemporaryDirectory(prefix="ppl-genai-")
    try:
        for name in _STAGED_MODEL_FILES:
            if name == "genai_config.json" and genai_config is not None:
                continue
            for base in (model_dir, repo_root):
                if _stage_file(
                    os.path.join(base, name),
                    os.path.join(temp_dir.name, name),
                ):
                    break

        onnx_dst_dir = os.path.join(temp_dir.name, rel_dir)
        os.makedirs(onnx_dst_dir, exist_ok=True)
        for entry in os.listdir(onnx_src_dir):
            if entry == base_name or entry.startswith(shard_prefixes):
                _stage_file(
                    os.path.join(onnx_src_dir, entry),
                    os.path.join(onnx_dst_dir, entry),
                )

        if genai_config is not None:
            with open(os.path.join(temp_dir.name, "genai_config.json"), "w") as f:
                json.dump(genai_config, f, indent=2)
    except BaseException:
        temp_dir.cleanup()
        raise

    return temp_dir


def _synthesize_genai_config(repo_root: str) -> dict | None:
    """Load HF config.json from repo_root and build a genai_config dict."""
    config_path = os.path.join(repo_root, "config.json")
    if not os.path.exists(config_path):
        return None

    try:
        with open(config_path) as f:
            hf_config = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(
            "Failed to read %s for genai_config synthesis: %s",
            config_path,
            e,
        )
        return None

    return _build_genai_config(hf_config)


def _load_genai_model(
    repo_root: str,
    model_path: str,
) -> tuple[og.Model | None, str, tempfile.TemporaryDirectory[str] | None]:
    """Load og.Model, staging/synthesizing config when needed for HF cache repos."""
    has_genai_config = os.path.exists(os.path.join(model_path, "genai_config.json"))

    if has_genai_config:
        try:
            return og.Model(model_path), model_path, None
        except (RuntimeError, OSError, ValueError) as e:
            if "External data path" not in str(e):
                logger.warning("Failed to load ONNX GenAI Model: %s", e)
                return None, model_path, None
            logger.info("Staging model files to resolve external-data path symlinks.")
            temp_dir = _stage_genai_model_dir(repo_root, model_path)
    else:
        genai_config = _synthesize_genai_config(repo_root)
        if genai_config is None:
            return None, model_path, None
        temp_dir = _stage_genai_model_dir(
            repo_root,
            model_path,
            genai_config=genai_config,
        )

    if temp_dir is None:
        return None, model_path, None

    logger.info("Staged ONNX GenAI model directory: %s", temp_dir.name)
    try:
        return og.Model(temp_dir.name), temp_dir.name, temp_dir
    except (RuntimeError, OSError, ValueError) as e:
        logger.warning("Failed to load ONNX GenAI Model: %s", e)
        temp_dir.cleanup()
        return None, model_path, None
    except BaseException:
        temp_dir.cleanup()
        raise


def load_model(
    model_id: str = "onnx-community/SmolLM2-135M-ONNX",
    *,
    load_genai: bool = True,
) -> model.ModelContext:
    """Download the model-artifacts from Hugging Face and initializes the
    ModelContext with onnxruntime-genai Model and Tokenizer.

    Args:
        model_id (str): The Hugging Face repository ID.
        load_genai (bool): Whether to initialize an onnxruntime-genai Model.

    Returns:
        model.ModelContext: The initialized model context.

    """
    logger.info("Loading model from %s...", model_id)

    # Download the model artifacts
    model_path = snapshot_download(repo_id=model_id)
    repo_root = model_path
    logger.info("Model artifacts available at: %s", model_path)

    # Determine the correct model directory
    # 1. Check if 'genai_config.json' exists in 'onnx' subdirectory (PREFERRED)
    if os.path.exists(os.path.join(model_path, "onnx", "genai_config.json")):
        logger.info(
            "Found 'genai_config.json' in 'onnx' subdir. Using %s/onnx",
            model_path,
        )
        model_path = os.path.join(model_path, "onnx")
    # 2. Check if genai_config.json exists in the root
    elif os.path.exists(os.path.join(model_path, "genai_config.json")):
        logger.info("Found 'genai_config.json' in root. Using %s", model_path)
    # 3. Fallback: check if 'onnx' directory exists (legacy/simple structure?)
    elif os.path.isdir(os.path.join(model_path, "onnx")):
        logger.info(
            "Found 'onnx' subdirectory, using it as model path: %s",
            os.path.join(model_path, "onnx"),
        )
        model_path = os.path.join(model_path, "onnx")

    # Load the model
    genai_model = None
    tokenizer = None
    temp_dir: tempfile.TemporaryDirectory[str] | None = None

    if load_genai:
        logger.info("Initializing ONNX GenAI Model...")
        genai_model, model_path, temp_dir = _load_genai_model(repo_root, model_path)

    # Initialize tokenizer
    logger.info("Initializing Tokenizer...")
    if genai_model:
        try:
            tokenizer = og.Tokenizer(genai_model)
        except BaseException:
            if temp_dir is not None:
                temp_dir.cleanup()
            raise
    else:
        # Fallback to 'tokenizers' library
        try:
            from tokenizers import CompiledTokenizer, Tokenizer

            tokenizer_candidates = [os.path.join(model_path, "tokenizer.json")]
            if repo_root != model_path:
                tokenizer_candidates.append(os.path.join(repo_root, "tokenizer.json"))
            tokenizer_json = next(
                (path for path in tokenizer_candidates if os.path.exists(path)),
                None,
            )
            if tokenizer_json is not None:
                logger.info(
                    "Falling back to 'tokenizers' library using %s",
                    tokenizer_json,
                )
                raw_tokenizer = Tokenizer.from_file(tokenizer_json).compile()

                # Create adapter to match OG interface
                class TokenizerAdapter:
                    def __init__(self, raw: "CompiledTokenizer") -> None:
                        self.raw = raw

                    def encode(self, text: str) -> np.ndarray:
                        encoded = self.raw.encode(text)
                        return np.array(encoded.ids, dtype=np.int32)

                tokenizer = TokenizerAdapter(raw_tokenizer)
            else:
                logger.error("No 'tokenizer.json' found for fallback.")
        except ImportError:
            logger.exception("'tokenizers' library not installed and og.Model failed.")
        except Exception:
            logger.exception("Error loading fallback tokenizer")

    if tokenizer is None:
        if temp_dir is not None:
            temp_dir.cleanup()
        logger.error("Failed to initialize any tokenizer. Exiting.")
        sys.exit(1)

    logger.info("Model and Tokenizer loaded successfully.")
    return model.ModelContext(model_path, tokenizer, genai_model, _temp_dir=temp_dir)


def load_test_data(filepath: str = "test_data.yaml") -> list[dict]:
    """Load test data from a YAML file."""
    with open(filepath) as f:
        return yaml.safe_load(f)


def get_test_texts(data: list[dict]) -> list[str]:
    """Extract texts from test data."""
    return [item["text"] for item in data]


def run_batch_perplexity(
    context: model.ModelContext,
    texts: list[str],
    calc_fn: Callable[
        [model.ModelContext, str],
        float,
    ] = perplexity.calculate_perplexity_onnxruntime_genai,
) -> list[float]:
    """Run perplexity calculation for a batch of texts."""
    results: list[float] = []
    for text in texts:
        score = calc_fn(context, text)
        results.append(score)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate perplexity of a text using SmolLM2-135M-ONNX",
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Input text to interpret. If not provided, reads from stdin.",
    )
    parser.add_argument(
        "--model",
        default="onnx-community/SmolLM2-135M-ONNX",
        help="Hugging Face model ID",
    )

    parser.add_argument(
        "--method",
        default="onnxruntime_optimized",
        help="Calculation method (suffix for calculate_perplexity_*)",
    )

    args = parser.parse_args()

    # Determine input text
    if args.text is not None:
        text = args.text
    else:
        logger.info("Reading text from stdin (Ctrl+D to finish)...")
        text = sys.stdin.read().removesuffix("\n").removesuffix("\r")

    if not text.strip():
        logger.error("Empty input text.")
        sys.exit(1)

    # Resolve calculation method
    method_name = f"calculate_perplexity_{args.method}"
    raw_calc_fn = getattr(perplexity, method_name, None)

    if raw_calc_fn is None:
        logger.error("Method '%s' not found in perplexity module.", method_name)
        available = [
            m for m in dir(perplexity) if m.startswith("calculate_perplexity_")
        ]
        logger.info("Available methods: %s", available)
        sys.exit(1)

    calc_fn = cast("Callable[[model.ModelContext, str], float]", raw_calc_fn)
    try:
        # Load Model
        # This part separates model management from calculation
        with load_model(
            args.model,
            load_genai=(args.method == "onnxruntime_genai"),
        ) as context:
            if args.method == "onnxruntime_genai" and context.og_model is None:
                logger.error(
                    "Method 'onnxruntime_genai' requires an ONNX GenAI model, "
                    "but loading failed. Try '--method onnxruntime_optimized'.",
                )
                sys.exit(1)

            # Calculate Perplexity
            logger.info(
                "Calculating perplexity for %d chars using method: %s...",
                len(text),
                args.method,
            )
            ppl = calc_fn(context, text)

            # Final result stays on stdout for CLI piping
            print(f"{ppl:.4f}")

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(130)
    except Exception:
        logger.exception("Error")
        # For deeper debugging, you might want to log the traceback here
        sys.exit(1)


if __name__ == "__main__":
    main()
