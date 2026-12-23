# Perplexity Calculator

A Python tool to calculate the perplexity of text using ONNX-based Language Models. This project provides multiple methods to compute perplexity, allowing for performance comparisons between [`onnxruntime-genai`](https://github.com/microsoft/onnxruntime-genai) and standard [`onnxruntime`](https://github.com/microsoft/onnxruntime) approaches.

## Project Structure

- `main.py`: Entry point for the CLI.
- `perplexity.py`: Core logic for perplexity calculation methods and backend registries.
- `model.py`: Model loading, staging, tokenizer adaptation, BOS resolution, and context management.
- `data_utils.py`: Test/benchmark YAML loading and batch execution helpers.
- `benchmark_*.py`: Scripts for performance profiling.

## Features

- **Backend Comparison**: Tools to evaluate scoring performance across different ONNX runtimes.
- **Flexible Input**: Accepts text via command-line arguments or standard input (stdin).
- **Custom Models**: Support for specifying different Hugging Face model IDs (must be ONNX compatible).

### Calculation Backends

| Method | Description |
| :--- | :--- |
| `onnxruntime_optimized` | (Default) Single-pass calculation using ONNX Runtime (fastest for scoring). |
| `onnxruntime_genai` | Uses the `onnxruntime-genai` API to process tokens sequentially (requires `genai_config.json`). |
| `onnxruntime_baseline` | Sequential execution with manual KV caching (for reference/debugging). |

### Recommended Model

For a lightweight and tested starting point, we recommend using [`SmolLM2-135M-ONNX`](https://huggingface.co/onnx-community/SmolLM2-135M-ONNX).

## Installation

This project is managed with [`uv`](https://github.com/astral-sh/uv).

1. **Clone the repository:**

    ```bash
    git clone https://github.com/kweinmeister/perplexity-calculator
    cd perplexity-calculator
    ```

2. **Install dependencies:**

    ```bash
    uv sync
    ```

## Usage

Calculate perplexity for a simple string:

```bash
uv run main.py "The quick brown fox jumps over the lazy dog"
```

Or pipe text via stdin:

```bash
echo "Hello world" | uv run main.py --method onnxruntime_optimized
```

### Advanced Options

```bash
usage: main.py [-h] [--file PATH] [--batch PATH] [--model MODEL]
               [--method METHOD] [--format {text,json}] [--bos | --no-bos]
               [text]

options:
  -h, --help            show this help message and exit
  --file PATH           Read input text from PATH (repeatable for batch scoring)
  --batch PATH          Read multiple inputs from PATH, one text per non-empty line
  --model MODEL         Hugging Face model ID (default: onnx-community/SmolLM2-135M-ONNX)
  --method METHOD       Calculation method: 'onnxruntime_optimized', 'onnxruntime_genai',
                        or 'onnxruntime_baseline' (default: onnxruntime_optimized)
  --format {text,json}  Output format (default: text)
  --bos, --no-bos       Force prepending (--bos) or stripping (--no-bos) a leading BOS
                        token. Default uses tokenizer output as-is.
```

#### File, Batch, JSON, and BOS Examples

Score one or more files while loading the model once:

```bash
uv run main.py --file doc1.txt --file doc2.txt
```

Score a batch file (one input per non-empty line):

```bash
uv run main.py --batch inputs.txt
```

Emit structured JSON (`perplexity`, `token_count`, and `mean_nll`; non-finite values serialize as `null`, and `token_count` counts all input tokens including any leading BOS token while `mean_nll` averages over the `token_count - 1` scored tokens):

```bash
uv run main.py --format json "The quick brown fox jumps over the lazy dog"
uv run main.py --batch inputs.txt --format json
```

Explicitly prepend or strip the leading BOS token:

```bash
uv run main.py --bos "Hello"
uv run main.py --no-bos "Hello world"
```

Single inputs (positional text or stdin) emit a bare float (`f"{ppl:.4f}"`) in `text` mode and a JSON object in `json` mode. Flagged file inputs (`--file` and `--batch`) always emit `<source>\t<ppl>` per line in `text` mode and a JSON array with a `source` field (`<path>` or `<path>:<line>`) in `json` mode.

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
