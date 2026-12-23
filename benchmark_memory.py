import argparse

import data_utils
from perplexity_calculator import model, perplexity


def profile_batch(
    model_id: str = model.DEFAULT_MODEL_ID,
    method: str = "onnxruntime_optimized",
) -> None:
    data = data_utils.load_test_data()
    texts = data_utils.get_test_texts(data)
    calc_fn = perplexity.METHODS[method]

    with model.load_model(model_id, backend=method) as context:
        if method == "onnxruntime_genai" and context.og_model is None:
            msg = f"Model '{model_id}' does not provide an ONNX GenAI model."
            raise RuntimeError(msg)
        data_utils.run_batch_perplexity(context, texts, calc_fn)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile memory usage for perplexity calculation.",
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
        help="Calculation method to profile",
    )
    args = parser.parse_args()
    profile_batch(model_id=args.model, method=args.method)


if __name__ == "__main__":
    main()
