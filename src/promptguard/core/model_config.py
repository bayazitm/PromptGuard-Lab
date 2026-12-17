from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    model_name: str
    feature_type: str
    classifier: str
    decision_threshold: float
    positive_label: str
    negative_label: str
    random_state: int
    version: str


SELECTED_MODEL = ModelConfig(
    model_name="word_logistic_regression",
    feature_type="word_tfidf",
    classifier="logistic_regression",
    decision_threshold=0.35,
    positive_label="injection",
    negative_label="benign",
    random_state=42,
    version="1.0.0",
)


def print_configuration():
    config = SELECTED_MODEL

    print("=" * 65)
    print("SELECTED MODEL CONFIGURATION")
    print("=" * 65)

    print(f"Model name: {config.model_name}")
    print(f"Feature type: {config.feature_type}")
    print(f"Classifier: {config.classifier}")

    print(
        f"Decision threshold: "
        f"{config.decision_threshold:.2f}"
    )

    print(f"Positive label: {config.positive_label}")
    print(f"Negative label: {config.negative_label}")
    print(f"Random state: {config.random_state}")
    print(f"Model version: {config.version}")


if __name__ == "__main__":
    print_configuration()
