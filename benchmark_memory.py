import data_utils
import model
import perplexity


def profile_batch() -> None:
    data = data_utils.load_test_data()
    texts = data_utils.get_test_texts(data)

    with model.load_model() as context:
        data_utils.run_batch_perplexity(
            context,
            texts,
            perplexity.calculate_perplexity_onnxruntime_genai,
        )


if __name__ == "__main__":
    profile_batch()
