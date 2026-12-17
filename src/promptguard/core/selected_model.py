import numpy as np

from promptguard.core.model_config import SELECTED_MODEL


def build_selected_model():
    if SELECTED_MODEL.model_name != "word_logistic_regression":
        raise ValueError(
            f"Unsupported model: {SELECTED_MODEL.model_name}"
        )

    from promptguard.training.train_logistic_regression import create_model

    model = create_model()

    model.set_params(
        classifier__random_state=SELECTED_MODEL.random_state
    )

    return model


def get_injection_scores(model, texts):
    probabilities = model.predict_proba(texts)

    classes = list(model.classes_)

    positive_index = classes.index(
        SELECTED_MODEL.positive_label
    )

    return probabilities[:, positive_index]


def predict_with_threshold(model, texts, threshold=None):
    if threshold is None:
        threshold = SELECTED_MODEL.decision_threshold

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    scores = get_injection_scores(
        model,
        texts,
    )

    predictions = np.where(
        scores > threshold,
        SELECTED_MODEL.positive_label,
        SELECTED_MODEL.negative_label,
    )

    return predictions, scores
