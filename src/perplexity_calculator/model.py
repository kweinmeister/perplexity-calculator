from __future__ import annotations

import json
import logging
import os
import posixpath
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, Self

import numpy as np
from huggingface_hub import snapshot_download

if TYPE_CHECKING:
    from collections.abc import Callable

    import onnxruntime as ort
    import onnxruntime_genai as og
    from tokenizers import CompiledTokenizer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "onnx-community/SmolLM2-135M-ONNX"
DEFAULT_ONNX_FILENAME = "model.onnx"
_FALLBACK_ONNX_FILENAMES = (
    "decoder_model_merged.onnx",
    "model_fp16.onnx",
    "model_q4.onnx",
    "model_q4f16.onnx",
    "model_int8.onnx",
    "model_quantized.onnx",
)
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


class TokenizerProtocol(Protocol):
    def encode(self, text: str) -> np.ndarray: ...


class TokenizerAdapter:
    """Adapter wrapping a tokenizers.CompiledTokenizer to match og.Tokenizer."""

    def __init__(
        self,
        raw: CompiledTokenizer,
        bos_token_id: int | None = None,
    ) -> None:
        self.raw = raw
        self.bos_token_id = bos_token_id

    def encode(self, text: str) -> np.ndarray:
        encoded = self.raw.encode(text)
        return np.array(encoded.ids, dtype=np.int32)


def _as_min_int(value: object, minimum: int) -> int | None:
    """Return value as an integer >= minimum, excluding booleans."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= minimum:
        return value
    return None


def _as_valid_token_id(value: object) -> int | None:
    """Return value as a non-negative integer token ID, excluding booleans."""
    return _as_min_int(value, 0)


def _should_load_genai(backend: str | None) -> bool:
    """Return True when the backend may use an ONNX Runtime GenAI model."""
    return backend is None or backend == "onnxruntime_genai"


def _extract_genai_decoder_filename(data: dict) -> str | None:
    """Extract model.decoder.filename from a parsed genai_config.json dict."""
    model_cfg = data.get("model")
    if not isinstance(model_cfg, dict):
        return None
    decoder_cfg = model_cfg.get("decoder")
    if not isinstance(decoder_cfg, dict):
        return None
    filename = decoder_cfg.get("filename")
    return str(filename) if filename else None


def _matches_onnx_or_shard(entry: str, base_name: str) -> bool:
    """Return True if entry is the target ONNX file or one of its shards."""
    return entry == base_name or entry.startswith((f"{base_name}_", f"{base_name}."))


@dataclass(frozen=True)
class _DownloadPlan:
    patterns: list[str]
    model_subdir: str | None = None


def _read_json_dict(path: str) -> dict | None:
    """Read a JSON object from path, returning None if absent or invalid."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        logger.warning("Failed to parse %s: %s", os.path.basename(path), e)
        return None
    except OSError as e:
        logger.warning("Failed to read %s: %s", path, e)
        return None
    return data if isinstance(data, dict) else None


def _first_json_dict(
    search_dirs: tuple[str, ...],
    filename: str,
) -> dict | None:
    """Return the first valid JSON object found for filename across search_dirs."""
    for base in search_dirs:
        data = _read_json_dict(os.path.join(base, filename))
        if data is not None:
            return data
    return None


def _resolve_bos_token_id(
    repo_root: str,
    model_path: str,
    *,
    include_genai_config: bool = True,
    token_to_id: Callable[[str], int | None] | None = None,
) -> int | None:
    """Resolve the model's BOS token ID from tokenizer/model config files."""
    search_dirs = (model_path,) if model_path == repo_root else (model_path, repo_root)

    tok_cfg = _first_json_dict(search_dirs, "tokenizer_config.json")
    if tok_cfg is not None:
        bos_id = _as_valid_token_id(tok_cfg.get("bos_token_id"))
        if bos_id is not None:
            return bos_id
        if "bos_token" in tok_cfg:
            bos_token = tok_cfg["bos_token"]
            if bos_token is None:
                # Explicit null means the tokenizer intentionally has no BOS token.
                return None
            if isinstance(bos_token, dict):
                bos_token = bos_token.get("content")
            if isinstance(bos_token, str) and bos_token and token_to_id is not None:
                try:
                    bos_id = _as_valid_token_id(token_to_id(bos_token))
                except (RuntimeError, ValueError, TypeError):
                    return None
                if bos_id is not None:
                    return bos_id

    hf_cfg = _first_json_dict(search_dirs, "config.json")
    if hf_cfg is not None:
        bos_id = _as_valid_token_id(hf_cfg.get("bos_token_id"))
        if bos_id is not None:
            return bos_id

    if include_genai_config:
        genai_cfg = _first_json_dict(search_dirs, "genai_config.json")
        if genai_cfg is not None:
            model_cfg = genai_cfg.get("model")
            if isinstance(model_cfg, dict):
                return _as_valid_token_id(model_cfg.get("bos_token_id"))

    return None


def _resolve_genai_bos_token_id(
    repo_root: str,
    orig_model_path: str,
    og_tokenizer: og.Tokenizer,
    *,
    has_repo_genai_config: bool,
) -> int | None:
    """Resolve BOS for an ONNX GenAI tokenizer without trusting synthesized 0."""
    bos_token_id = _resolve_bos_token_id(
        repo_root,
        orig_model_path,
        include_genai_config=has_repo_genai_config,
        token_to_id=og_tokenizer.to_token_id,
    )
    if bos_token_id is None and has_repo_genai_config:
        return _as_valid_token_id(og_tokenizer.bos_token_id)
    return bos_token_id


def _resolve_max_context_length(repo_root: str, model_path: str) -> int | None:
    """Resolve max context length from config.json or genai_config.json."""
    search_dirs = (model_path,) if model_path == repo_root else (model_path, repo_root)
    hf_cfg = _first_json_dict(search_dirs, "config.json")
    if hf_cfg is not None:
        max_pos = _as_min_int(hf_cfg.get("max_position_embeddings"), 2)
        if max_pos is not None:
            return max_pos

    genai_cfg = _first_json_dict(search_dirs, "genai_config.json")
    if genai_cfg is not None:
        model_cfg = genai_cfg.get("model")
        if isinstance(model_cfg, dict):
            return _as_min_int(model_cfg.get("context_length"), 2)
    return None


def _select_genai_target(
    model_id: str,
    repo_files: list[str],
    file_set: set[str],
) -> tuple[str, str] | None:
    """Find a genai_config.json whose decoder.filename actually exists in the repo.

    Lets metadata download errors propagate so callers fall back to a full
    snapshot download instead of selecting a potentially wrong ONNX file.
    """
    from huggingface_hub import hf_hub_download

    candidates = [f for f in repo_files if posixpath.basename(f) == "genai_config.json"]
    if not candidates:
        return None

    def rank(path: str) -> tuple[int, str]:
        if path == "onnx/genai_config.json":
            return (0, path)
        if path == "genai_config.json":
            return (1, path)
        if "cpu" in path.lower():
            return (2, path)
        return (3, path)

    for cfg_path in sorted(candidates, key=rank):
        local_cfg = hf_hub_download(repo_id=model_id, filename=cfg_path)
        data = _read_json_dict(local_cfg)
        if data is None:
            continue
        filename = _extract_genai_decoder_filename(data)
        if filename is None:
            continue
        cfg_dir = posixpath.dirname(cfg_path)
        resolved = posixpath.normpath(posixpath.join(cfg_dir, filename))
        if resolved in file_set:
            return cfg_path, resolved
    return None


def _discover_download_plan(
    model_id: str,
    *,
    backend: str | None = None,
) -> _DownloadPlan | None:
    """Discover minimal HF allow_patterns and preferred model subdirectory.

    Returns None on metadata errors so callers fall back to full download.
    """
    from huggingface_hub import HfApi

    try:
        repo_files = list(HfApi().list_repo_files(repo_id=model_id))
    except Exception as e:
        logger.warning(
            "Could not list files for %s (%s); falling back to full download.",
            model_id,
            e,
        )
        return None

    file_set = set(repo_files)
    chosen_genai_cfg: str | None = None
    target_onnx: str | None = None

    if _should_load_genai(backend):
        try:
            genai_match = _select_genai_target(model_id, repo_files, file_set)
        except Exception as e:
            logger.warning(
                "Could not inspect genai_config.json for %s (%s); "
                "falling back to full download.",
                model_id,
                e,
            )
            return None
        if genai_match is not None:
            chosen_genai_cfg, target_onnx = genai_match

    if target_onnx is None:
        for name in (DEFAULT_ONNX_FILENAME, *_FALLBACK_ONNX_FILENAMES):
            for rel_dir in ("onnx", ""):
                candidate = posixpath.join(rel_dir, name)
                if candidate in file_set:
                    target_onnx = candidate
                    break
            if target_onnx is not None:
                break
        if target_onnx is None:
            onnx_files = sorted(f for f in repo_files if f.endswith(".onnx"))
            target_onnx = onnx_files[0] if onnx_files else None

    if target_onnx is None:
        return None

    patterns: set[str] = set()
    target_dir, target_base = posixpath.split(target_onnx)
    # Exclude genai_config.json unless explicitly validated above so stale or
    # conflicting configs do not break ORT session lookup.
    allowed_cfg_names = set(_STAGED_MODEL_FILES) - {"genai_config.json"}
    cfg_dirs = {"", target_dir}
    model_subdir: str | None = target_dir or None
    if chosen_genai_cfg is not None:
        patterns.add(chosen_genai_cfg)
        genai_dir = posixpath.dirname(chosen_genai_cfg)
        cfg_dirs.add(genai_dir)
        model_subdir = genai_dir or None

    for f in repo_files:
        f_dir, f_name = posixpath.split(f)
        is_cfg = f_dir in cfg_dirs and f_name in allowed_cfg_names
        is_target = f_dir == target_dir and _matches_onnx_or_shard(f_name, target_base)
        if is_cfg or is_target:
            patterns.add(f)

    return _DownloadPlan(patterns=sorted(patterns), model_subdir=model_subdir)


def _read_genai_onnx_filename(model_dir: str) -> str:
    """Read decoder.filename from genai_config.json if present."""
    data = _read_json_dict(os.path.join(model_dir, "genai_config.json"))
    if data is None:
        return DEFAULT_ONNX_FILENAME
    filename = _extract_genai_decoder_filename(data)
    return filename if filename is not None else DEFAULT_ONNX_FILENAME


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
                "filename": DEFAULT_ONNX_FILENAME,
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
            if _matches_onnx_or_shard(entry, base_name):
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


def _resolve_model_dir(
    repo_root: str,
    *,
    preferred_subdir: str | None = None,
) -> str:
    """Select the subdirectory containing genai_config.json or ONNX artifacts."""
    if preferred_subdir:
        preferred = os.path.join(repo_root, *preferred_subdir.split("/"))
        if os.path.isdir(preferred):
            logger.info("Using discovered model directory: %s", preferred)
            return preferred
    onnx_subdir = os.path.join(repo_root, "onnx")
    if os.path.exists(os.path.join(onnx_subdir, "genai_config.json")):
        logger.info(
            "Found 'genai_config.json' in 'onnx' subdir. Using %s",
            onnx_subdir,
        )
        return onnx_subdir
    if os.path.exists(os.path.join(repo_root, "genai_config.json")):
        logger.info("Found 'genai_config.json' in root. Using %s", repo_root)
        return repo_root
    if os.path.isdir(onnx_subdir):
        logger.info(
            "Found 'onnx' subdirectory, using it as model path: %s",
            onnx_subdir,
        )
        return onnx_subdir
    return repo_root


def _load_genai_model(
    repo_root: str,
    model_path: str,
) -> tuple[og.Model | None, str, tempfile.TemporaryDirectory[str] | None]:
    """Load og.Model, staging/synthesizing config when needed for HF cache repos."""
    import onnxruntime_genai as og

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


def _load_fallback_tokenizer(
    repo_root: str,
    model_path: str,
) -> TokenizerProtocol | None:
    """Load tokenizer.json via the tokenizers library when og.Model is unavailable."""
    try:
        from tokenizers import Tokenizer

        tokenizer_candidates = [os.path.join(model_path, "tokenizer.json")]
        if repo_root != model_path:
            tokenizer_candidates.append(os.path.join(repo_root, "tokenizer.json"))
        tokenizer_json = next(
            (path for path in tokenizer_candidates if os.path.exists(path)),
            None,
        )
        if tokenizer_json is None:
            logger.error("No 'tokenizer.json' found for fallback.")
            return None

        logger.info("Falling back to 'tokenizers' library using %s", tokenizer_json)
        raw_tokenizer = Tokenizer.from_file(tokenizer_json).compile()
        bos_token_id = _resolve_bos_token_id(
            repo_root,
            model_path,
            token_to_id=raw_tokenizer.token_to_id,
        )
        return TokenizerAdapter(raw_tokenizer, bos_token_id=bos_token_id)
    except ImportError:
        logger.exception("'tokenizers' library not installed and og.Model failed.")
        return None
    except Exception:
        logger.exception("Error loading fallback tokenizer")
        return None


@dataclass
class ModelContext:
    model_path: str
    tokenizer: TokenizerProtocol
    og_model: og.Model | None = None
    bos_token_id: int | None = None
    max_context_length: int | None = None
    _temp_dir: tempfile.TemporaryDirectory[str] | None = field(
        default=None,
        repr=False,
    )
    _ort_session: ort.InferenceSession | None = field(default=None, init=False)
    _empty_past_key_values: dict[str, np.ndarray] | None = field(
        default=None,
        init=False,
    )
    _position_ids_dtype: np.dtype | None = field(default=None, init=False)
    _position_ids_checked: bool = field(default=False, init=False)
    _has_use_cache_branch: bool | None = field(default=None, init=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self) -> None:
        """Release loaded runtimes and any temporary staging directory."""
        self._closed = True
        self._ort_session = None
        self._empty_past_key_values = None
        self.og_model = None
        self._position_ids_dtype = None
        self._position_ids_checked = False
        self._has_use_cache_branch = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def ort_session(self) -> ort.InferenceSession:
        if self._closed:
            msg = "ModelContext is closed."
            raise RuntimeError(msg)
        if self._ort_session is None:
            import onnxruntime as ort

            onnx_filename = _read_genai_onnx_filename(self.model_path)
            candidates = [
                os.path.join(self.model_path, onnx_filename),
                os.path.join(self.model_path, "onnx", onnx_filename),
            ]
            if onnx_filename != DEFAULT_ONNX_FILENAME:
                candidates.extend(
                    [
                        os.path.join(self.model_path, DEFAULT_ONNX_FILENAME),
                        os.path.join(self.model_path, "onnx", DEFAULT_ONNX_FILENAME),
                    ],
                )
            elif not os.path.isfile(os.path.join(self.model_path, "genai_config.json")):
                for fallback in _FALLBACK_ONNX_FILENAMES:
                    candidates.extend(
                        [
                            os.path.join(self.model_path, fallback),
                            os.path.join(self.model_path, "onnx", fallback),
                        ],
                    )
            onnx_file = next(
                (path for path in candidates if os.path.isfile(path)),
                candidates[0],
            )

            logger.info("Initializing ONNX Runtime session from %s", onnx_file)
            self._ort_session = ort.InferenceSession(onnx_file)
        return self._ort_session

    @property
    def empty_past_key_values(self) -> dict[str, np.ndarray]:
        """Return initialized empty past_key_values tensors for low-level ORT."""
        if self._empty_past_key_values is None:
            logger.info("Initializing empty KV cache tensors for low-level session")
            self._empty_past_key_values = {}
            session = self.ort_session
            for input_meta in session.get_inputs():
                if input_meta.name.startswith("past_key_values"):
                    shape = []
                    for dim in input_meta.shape:
                        if isinstance(dim, str):
                            if "batch" in dim.lower():
                                shape.append(1)
                            elif "seq" in dim.lower():
                                shape.append(0)
                            else:
                                logger.warning(
                                    "Unknown symbolic dimension '%s' in KV cache "
                                    "shape. Assuming 1. This may cause issues with "
                                    "some models.",
                                    dim,
                                )
                                shape.append(1)
                        else:
                            shape.append(dim)

                    dtype = np.float32
                    if "float16" in input_meta.type:
                        dtype = np.float16
                    elif "double" in input_meta.type:
                        dtype = np.float64

                    self._empty_past_key_values[input_meta.name] = np.zeros(
                        shape,
                        dtype=dtype,
                    )
        return self._empty_past_key_values

    @property
    def position_ids_dtype(self) -> np.dtype | None:
        """Return the required position_ids dtype if declared by the ORT graph."""
        if not self._position_ids_checked:
            self._position_ids_dtype = None
            for input_meta in self.ort_session.get_inputs():
                name = getattr(input_meta, "name", None)
                if name == "position_ids":
                    ort_type = str(getattr(input_meta, "type", ""))
                    self._position_ids_dtype = (
                        np.dtype(np.int32)
                        if "int32" in ort_type
                        else np.dtype(np.int64)
                    )
                    break
            self._position_ids_checked = True
        return self._position_ids_dtype

    @property
    def has_use_cache_branch(self) -> bool:
        """Return True if the ORT graph declares a use_cache_branch input."""
        if self._has_use_cache_branch is None:
            self._has_use_cache_branch = any(
                getattr(input_meta, "name", None) == "use_cache_branch"
                for input_meta in self.ort_session.get_inputs()
            )
        return self._has_use_cache_branch


def load_model(
    model_id: str = DEFAULT_MODEL_ID,
    *,
    backend: str | None = None,
) -> ModelContext:
    """Download model artifacts from Hugging Face and initialize a ModelContext.

    Args:
        model_id: Hugging Face repository ID.
        backend: Optional backend name. When ``None`` or
            ``"onnxruntime_genai"``, attempts to initialize an
            ``onnxruntime-genai`` Model; otherwise skips GenAI initialization.

    Returns:
        ModelContext: The initialized model context.

    Raises:
        RuntimeError: If neither an ONNX GenAI tokenizer nor a fallback
            ``tokenizer.json`` can be initialized.

    """
    logger.info("Loading model from %s...", model_id)

    plan = _discover_download_plan(model_id, backend=backend)
    if plan is not None:
        repo_root = snapshot_download(
            repo_id=model_id,
            allow_patterns=plan.patterns,
        )
    else:
        repo_root = snapshot_download(repo_id=model_id)
    logger.info("Model artifacts available at: %s", repo_root)
    model_path = _resolve_model_dir(
        repo_root,
        preferred_subdir=plan.model_subdir if plan is not None else None,
    )
    orig_model_path = model_path
    has_repo_genai_config = os.path.isfile(
        os.path.join(orig_model_path, "genai_config.json"),
    )
    max_context_length = _resolve_max_context_length(repo_root, orig_model_path)

    should_load_genai = _should_load_genai(backend)
    genai_model = None
    tokenizer: TokenizerProtocol | None = None
    bos_token_id: int | None = None
    temp_dir: tempfile.TemporaryDirectory[str] | None = None

    if should_load_genai:
        logger.info("Initializing ONNX GenAI Model...")
        genai_model, model_path, temp_dir = _load_genai_model(repo_root, model_path)

    logger.info("Initializing Tokenizer...")
    if genai_model is not None:
        import onnxruntime_genai as og

        try:
            og_tokenizer = og.Tokenizer(genai_model)
        except BaseException:
            if temp_dir is not None:
                temp_dir.cleanup()
            raise
        tokenizer = og_tokenizer
        bos_token_id = _resolve_genai_bos_token_id(
            repo_root,
            orig_model_path,
            og_tokenizer,
            has_repo_genai_config=has_repo_genai_config,
        )
    else:
        tokenizer = _load_fallback_tokenizer(repo_root, model_path)
        if isinstance(tokenizer, TokenizerAdapter):
            bos_token_id = tokenizer.bos_token_id

    if tokenizer is None:
        if temp_dir is not None:
            temp_dir.cleanup()
        msg = "Failed to initialize any tokenizer."
        raise RuntimeError(msg)

    logger.info("Model and Tokenizer loaded successfully.")
    return ModelContext(
        model_path,
        tokenizer,
        genai_model,
        bos_token_id=bos_token_id,
        max_context_length=max_context_length,
        _temp_dir=temp_dir,
    )
