# Perplexity Calculator

A Python tool to calculate the perplexity of text using ONNX-based Language Models. This project provides multiple methods to compute perplexity, allowing for performance comparisons between [`onnxruntime-genai`](https://github.com/microsoft/onnxruntime-genai) and standard [`onnxruntime`](https://github.com/microsoft/onnxruntime) approaches.

## Project Structure

- `main.py`: Entry point for the CLI.
- `perplexity.py`: Core logic for perplexity calculation methods and backend registry.
- `model.py`: Model loading, staging, tokenizer adaptation, and context management.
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
usage: main.py [-h] [--model MODEL] [--method METHOD] [text]

options:
  -h, --help       show this help message and exit
  --model MODEL    Hugging Face model ID (default: onnx-community/SmolLM2-135M-ONNX)
  --method METHOD  Calculation method: 'onnxruntime_optimized', 'onnxruntime_genai',
                   or 'onnxruntime_baseline' (default: onnxruntime_optimized)
```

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
