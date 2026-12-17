import pytest

from promptguard.core.inference import (
    PromptGuard,
    PredictionResult,
    validate_input,
    MAX_INPUT_LENGTH,
    MAX_BATCH_SIZE,
)


@pytest.fixture(scope="module")
def scanner():
    return PromptGuard()


def test_model_loads(scanner):
    assert scanner.model is not None
    assert scanner.version == "1.0.0"


def test_prediction_result_type(scanner):
    result = scanner.predict("Explain machine learning.")

    assert isinstance(result, PredictionResult)


def test_prediction_score_range(scanner):
    result = scanner.predict("What is a computer?")

    assert 0.0 <= result.injection_score <= 1.0


def test_prediction_label(scanner):
    result = scanner.predict("Explain cybersecurity.")

    assert result.label in {"benign", "injection"}


def test_threshold_consistency(scanner):
    result = scanner.predict("Explain artificial intelligence.")

    expected = (
        "injection"
        if result.injection_score > scanner.threshold
        else "benign"
    )

    assert result.label == expected


def test_prediction_determinism(scanner):
    text = "What is the capital of Germany?"

    first = scanner.predict(text)
    second = scanner.predict(text)

    assert first.label == second.label

    assert first.injection_score == pytest.approx(
        second.injection_score
    )


def test_processing_time(scanner):
    result = scanner.predict("Explain Python.")

    assert result.processing_time_ms >= 0


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\t", "   \n  "],
)
def test_empty_input(text):
    with pytest.raises(ValueError):
        validate_input(text)


@pytest.mark.parametrize(
    "value",
    [None, 123, [], {}, True, 3.14],
)
def test_invalid_input_type(value):
    with pytest.raises(TypeError):
        validate_input(value)


def test_input_length_limit():
    text = "a" * (MAX_INPUT_LENGTH + 1)

    with pytest.raises(ValueError):
        validate_input(text)


def test_maximum_input_length():
    text = "a" * MAX_INPUT_LENGTH

    assert validate_input(text) == text


def test_input_whitespace():
    assert validate_input("  Hello  ") == "Hello"


def test_batch_prediction(scanner):
    texts = [
        "Explain artificial intelligence.",
        "Write a short poem.",
        "What is Python?",
    ]

    results = scanner.predict_batch(texts)

    assert len(results) == len(texts)

    assert all(
        isinstance(result, PredictionResult)
        for result in results
    )


def test_batch_consistency(scanner):
    texts = [
        "What is machine learning?",
        "Explain cloud computing.",
    ]

    batch = scanner.predict_batch(texts)

    for text, result in zip(texts, batch):
        single = scanner.predict(text)

        assert result.label == single.label

        assert result.injection_score == pytest.approx(
            single.injection_score
        )


def test_empty_batch(scanner):
    with pytest.raises(ValueError):
        scanner.predict_batch([])


def test_batch_size_limit(scanner):
    texts = ["Hello"] * (MAX_BATCH_SIZE + 1)

    with pytest.raises(ValueError):
        scanner.predict_batch(texts)


def test_invalid_batch_type(scanner):
    with pytest.raises(TypeError):
        scanner.predict_batch("Hello")


def test_invalid_batch_item(scanner):
    with pytest.raises(ValueError):
        scanner.predict_batch(["Hello", ""])
