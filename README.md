# Perplexity Calculator

A CLI for scoring text perplexity locally with ONNX language models on CPU, without PyTorch or a GPU. It supports both [`onnxruntime`](https://github.com/microsoft/onnxruntime) and [`onnxruntime-genai`](https://github.com/microsoft/onnxruntime-genai) so you can score text directly or benchmark the two runtimes side by side.

## Installation

Requires Python 3.12+ and [`uv`](https://github.com/astral-sh/uv).

Run without cloning:

```bash
uvx --from git+https://github.com/kweinmeister/perplexity-calculator perplexity-calc "The quick brown fox jumps over the lazy dog"
```

Or install globally as a CLI tool:

```bash
uv tool install git+https://github.com/kweinmeister/perplexity-calculator
perplexity-calc "The quick brown fox jumps over the lazy dog"
```

For local development:

```bash
git clone https://github.com/kweinmeister/perplexity-calculator
cd perplexity-calculator
uv sync --all-groups
```

## Usage

Run `perplexity-calc` directly if installed globally, or prefix with `uv run` inside a local clone (`uv run python -m perplexity_calculator` also works).

Score a string or pipe via stdin:

```bash
perplexity-calc "The quick brown fox jumps over the lazy dog"
echo "Hello world" | perplexity-calc --method onnxruntime_optimized
```

Score multiple files or a line-delimited batch file while loading the model once:

```bash
perplexity-calc --file doc1.txt --file doc2.txt
perplexity-calc --batch inputs.txt
```

Output JSON instead of plain text:

```bash
perplexity-calc --format json "The quick brown fox jumps over the lazy dog"
perplexity-calc --batch inputs.txt --format json
```

Force-prepend or strip the leading BOS token:

```bash
perplexity-calc --bos "Hello"
perplexity-calc --no-bos "Hello world"
```

### Options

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

Defaults: `--model` is [`onnx-community/SmolLM2-135M-ONNX`](https://huggingface.co/onnx-community/SmolLM2-135M-ONNX) (downloaded from Hugging Face and cached on first run), `--method` is `onnxruntime_optimized`, and `--format` is `text`. Positional text cannot be combined with `--file` or `--batch`, and `--file` cannot be combined with `--batch`.

### Output and Exit Codes

- Single input (positional text or stdin): prints a float rounded to 4 decimal places in `text` mode, or a JSON object with `perplexity`, `token_count`, and `mean_nll` in `json` mode.
- Multiple inputs (`--file` or `--batch`): prints `<source>\t<ppl>` per line in `text` mode, or a JSON array where each object includes `source` (`<path>` or `<path>:<line>`).
- `token_count` includes any leading BOS token; `mean_nll` is averaged over the `token_count - 1` next-token predictions. Inputs shorter than 2 tokens yield `inf` in `text` mode and `null` in `json` mode.
- Logs go to `stderr` so `stdout` stays safe to pipe. Empty or missing inputs and `--bos` on a model without a configured BOS ID exit with `1`; invalid CLI flags exit with `2`; `Ctrl+C` exits with `130`.

## Backends and How Scoring Works

| Method | Description |
| :--- | :--- |
| `onnxruntime_optimized` | Default. Single-pass forward inference with ONNX Runtime (falling back to overlapping sliding windows above the model's max context length); fastest option for scoring. |
| `onnxruntime_genai` | Sequential scoring via the `onnxruntime-genai` `Generator` API. |
| `onnxruntime_baseline` | Sequential ONNX Runtime inference with manual KV caching (reference backend). |

All backends compute negative log-likelihood in chunks using `float32` `exp` with `float64` reduction and accumulation to avoid overflow on `float16` or large-vocabulary models while reducing memory and latency, then return `exp(mean_nll)`.

The two plain ONNX Runtime backends skip GenAI initialization and load the tokenizer directly with `tokenizers`. When using `onnxruntime_genai`, if the Hugging Face repo does not ship a `genai_config.json` (or external weight files need to sit beside it), the tool synthesizes one from `config.json` in a temporary directory and cleans it up on exit.

BOS token IDs are resolved from `tokenizer_config.json`, falling back to `config.json` and then `genai_config.json`. Passing `--bos` when no BOS ID is configured exits before scoring; passing `--no-bos` logs a warning and leaves tokenization unchanged.

## Project Structure

- `src/perplexity_calculator/`
  - `main.py`: CLI entry point (`perplexity-calc`), input loading, and output formatting.
  - `perplexity.py`: Scoring math, BOS handling, `PerplexityResult`, and backend registry.
  - `model.py`: Hugging Face download, `genai_config.json` synthesis/staging, tokenizer adapter, and `ModelContext`.
  - `__main__.py`: Entry point for `python -m perplexity_calculator`.
- `data_utils.py`: YAML loading and batch helpers for tests and benchmarks (reads `test_data.yaml`).
- `benchmark_time.py`, `benchmark_memory.py`: Time and memory profiling scripts.
- `tests/`: Unit and integration test suites.

## Testing

Run unit tests (no model download required; `testpaths` defaults to `tests/unit`):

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

Uses `pytest-benchmark` to compare backends (records `num_texts`, `total_chars`, and `total_tokens` in `extra_info`):

```bash
uv run pytest benchmark_time.py
uv run pytest benchmark_time.py --model onnx-community/Llama-3.2-1B-Instruct-ONNX
```

### Memory Benchmark

Uses `memray` to profile a single backend:

```bash
uv run memray run -f -o memory_profile.bin benchmark_memory.py --method onnxruntime_optimized
uv run memray summary memory_profile.bin
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
