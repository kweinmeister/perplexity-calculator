# Perplexity Calculator

A lightweight CLI for computing text perplexity locally with ONNX language models—no PyTorch or GPU required. It supports both standard [`onnxruntime`](https://github.com/microsoft/onnxruntime) and [`onnxruntime-genai`](https://github.com/microsoft/onnxruntime-genai), with three interchangeable scoring backends for fast evaluation and performance benchmarking.

## Why Use This

- **Low-friction local scoring:** Runs directly via `uvx` or `uv tool install` using CPU-friendly ONNX models from Hugging Face (cached locally after the first download).
- **Scriptable CLI:** Accepts positional text, stdin, repeatable `--file` inputs, or line-delimited `--batch` files while loading the model once; logs go to `stderr` so `stdout` stays clean for piping and `jq`.
- **Reproducible, numerically stable math:** Computes chunked `float64` log-softmax negative log-likelihood (`exp(mean_nll)`) to avoid overflow on `float16` or large-vocabulary models.
- **Explicit BOS token control:** Inspects model/tokenizer configs to resolve `bos_token_id` and lets you force `--bos` or `--no-bos` for apples-to-apples comparisons across tokenizers.
- **Broad ONNX repo compatibility:** Synthesizes a temporary `genai_config.json` from `config.json` when using `onnxruntime_genai` on repos that omit one, and skips GenAI initialization entirely for the default ONNX Runtime backend.

## Project Structure

- `src/perplexity_calculator/`: Installable package.
  - `__init__.py`: Package marker.
  - `__main__.py`: Enables `python -m perplexity_calculator`.
  - `main.py`: CLI entry point (`perplexity-calc`), input loading, and output formatting.
  - `perplexity.py`: Perplexity math, BOS token handling, `PerplexityResult`, and backend registry (`METHODS`).
  - `model.py`: Hugging Face download, optional `genai_config.json` synthesis/staging, tokenizer adaptation, BOS resolution, and `ModelContext`.
- `data_utils.py`: Test/benchmark YAML loading and batch execution helpers (uses `test_data.yaml`).
- `benchmark_time.py` / `benchmark_memory.py`: Time and memory profiling scripts.
- `tests/`: Unit and integration test suites.

## Features

### Calculation Backends

| Method | Description |
| :--- | :--- |
| `onnxruntime_optimized` | **(Default)** Single-pass forward inference using ONNX Runtime—fastest option for scoring text. |
| `onnxruntime_genai` | Sequential scoring via the `onnxruntime-genai` `Generator` API. Uses the repo's `genai_config.json` if present, or synthesizes a temporary one from `config.json`. |
| `onnxruntime_baseline` | Sequential ONNX Runtime execution with manual KV caching (reference/debugging backend). |

### Recommended Model

For a fast, lightweight starting point, the default model is [`onnx-community/SmolLM2-135M-ONNX`](https://huggingface.co/onnx-community/SmolLM2-135M-ONNX). Any compatible causal LM ONNX repository on Hugging Face can be passed via `--model`.

## How It Works

1. **Input validation (before model load):** Reads positional text, stdin (stripping at most one trailing LF/CRLF), `--file` paths, or non-empty lines from `--batch`. Empty inputs fail fast with exit code `1`.
2. **Model loading & staging:** Downloads artifacts via `huggingface_hub.snapshot_download`. For `onnxruntime_optimized` and `onnxruntime_baseline`, GenAI initialization is skipped and the `tokenizers` library is used directly. For `onnxruntime_genai`, if `genai_config.json` is missing (or external-data layout requires co-located files), a temporary staging directory is created and cleaned up when scoring finishes.
3. **Tokenization & BOS resolution:** Resolves `bos_token_id` from `tokenizer_config.json`, then `config.json`, then `genai_config.json` (when not synthesized). Default mode keeps tokenizer output as-is; `--bos` prepends the BOS token if absent (exiting with an error if no BOS ID is configured); `--no-bos` strips a leading BOS token if present (warning and leaving output unchanged if no BOS ID is configured).
4. **Scoring:** For token sequence $t_0, \dots, t_{n-1}$, accumulates negative log-likelihoods over the $n - 1$ next-token predictions in `float64` chunks (128 tokens per chunk) and computes $\text{perplexity} = \exp(\text{mean\_nll})$. Inputs with fewer than 2 tokens yield `inf` in `text` mode and `null` in `json` mode.

## Installation

This project is managed with [`uv`](https://github.com/astral-sh/uv) and requires Python 3.12+.

### Quick Use (No Clone Required)

Run directly with `uvx`:

```bash
uvx --from git+https://github.com/kweinmeister/perplexity-calculator perplexity-calc "The quick brown fox jumps over the lazy dog"
```

Or install it as a global CLI tool:

```bash
uv tool install git+https://github.com/kweinmeister/perplexity-calculator
perplexity-calc "The quick brown fox jumps over the lazy dog"
```

### Local Development

1. **Clone the repository:**

    ```bash
    git clone https://github.com/kweinmeister/perplexity-calculator
    cd perplexity-calculator
    ```

2. **Install dependencies (editable install + dev tools):**

    ```bash
    uv sync --all-groups
    ```

## Usage

After installing globally, invoke `perplexity-calc` directly; from a local clone, prefix with `uv run` (or run `uv run python -m perplexity_calculator`).

Calculate perplexity for a simple string:

```bash
perplexity-calc "The quick brown fox jumps over the lazy dog"
```

Or pipe text via stdin:

```bash
echo "Hello world" | perplexity-calc --method onnxruntime_optimized
```

### CLI Options

```text
usage: perplexity-calc [-h] [--file PATH] [--batch PATH] [--model MODEL]
                       [--method {onnxruntime_optimized,onnxruntime_genai,onnxruntime_baseline}]
                       [--format {text,json}] [--bos | --no-bos]
                       [text]

Calculate perplexity of text using ONNX language models.

positional arguments:
  text                  Input text to interpret. If not provided, reads from
                        stdin.

options:
  -h, --help            show this help message and exit
  --file PATH           Read input text from PATH (repeatable for batch
                        scoring).
  --batch PATH          Read multiple inputs from PATH, one text per non-empty
                        line.
  --model MODEL         Hugging Face model ID
  --method {onnxruntime_optimized,onnxruntime_genai,onnxruntime_baseline}
                        Calculation method
  --format {text,json}  Output format (default: text).
  --bos, --no-bos       Force prepending (--bos) or stripping (--no-bos) a
                        leading BOS token. Default uses tokenizer output as-
                        is.
```

Defaults: `--model` is `onnx-community/SmolLM2-135M-ONNX`, `--method` is `onnxruntime_optimized`, and `--format` is `text`. Positional text cannot be combined with `--file` or `--batch`, and `--file` cannot be combined with `--batch`.

### File, Batch, JSON, and BOS Examples

Score one or more files while loading the model once:

```bash
perplexity-calc --file doc1.txt --file doc2.txt
```

Score a batch file (one input per non-empty line):

```bash
perplexity-calc --batch inputs.txt
```

Emit structured JSON (`perplexity`, `token_count`, and `mean_nll`; non-finite values serialize as `null`; `token_count` counts all input tokens including any leading BOS token while `mean_nll` averages over the `token_count - 1` scored tokens):

```bash
perplexity-calc --format json "The quick brown fox jumps over the lazy dog"
# {"perplexity": ..., "token_count": ..., "mean_nll": ...}

perplexity-calc --batch inputs.txt --format json
# [{"source": "inputs.txt:1", "perplexity": ..., "token_count": ..., "mean_nll": ...}]
```

Explicitly prepend or strip the leading BOS token:

```bash
perplexity-calc --bos "Hello"
perplexity-calc --no-bos "Hello world"
```

### Output Contract

- **Single input** (positional text or stdin): bare float (`f"{ppl:.4f}"`) in `text` mode, or a JSON object in `json` mode.
- **Flagged inputs** (`--file` or `--batch`): `<source>\t<ppl>` per line in `text` mode, or a JSON array with a `source` field (`<path>` or `<path>:<line>`) in `json` mode.
- **Logs & errors:** All `INFO`/`WARNING`/`ERROR` messages go to `stderr`. Missing/empty inputs and `--bos` without a configured BOS ID exit with status `1` (invalid CLI flags exit with `2`, `Ctrl+C` exits with `130`).

## Testing

Run unit tests (no model download required; default via `testpaths` in `pyproject.toml`):

```bash
uv run pytest
```

Run integration tests (defaults to `onnx-community/SmolLM2-135M-ONNX`):

```bash
uv run pytest tests/integration
uv run pytest tests/integration --model onnx-community/Llama-3.2-1B-Instruct-ONNX
```

## Benchmarking

### Time Benchmark

Uses `pytest-benchmark` to compare calculation methods (recording `num_texts`, `total_chars`, and `total_tokens` in `extra_info`):

```bash
uv run pytest benchmark_time.py
uv run pytest benchmark_time.py --model onnx-community/Llama-3.2-1B-Instruct-ONNX
```

### Memory Benchmark

Uses `memray` to profile memory usage for a single backend:

```bash
uv run memray run -f -o memory_profile.bin benchmark_memory.py --method onnxruntime_optimized
uv run memray summary memory_profile.bin
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
