import numpy as np
import pytest

from dataclasses import FrozenInstanceError

from promptguard.core.model_config import SELECTED_MODEL
from promptguard.core.selected_model import predict_with_threshold


class MockModel:
    classes_ = np.array(["benign", "injection"])

    def predict_proba(self, texts):
        return np.array([
            [0.90, 0.10],
            [0.65, 0.35],
            [0.20, 0.80],
        ])


def test_threshold_range():
    assert 0 <= SELECTED_MODEL.decision_threshold <= 1


def test_different_class_labels():
    assert (
        SELECTED_MODEL.positive_label
        != SELECTED_MODEL.negative_label
    )


def test_immutable_configuration():
    with pytest.raises(FrozenInstanceError):
        SELECTED_MODEL.decision_threshold = 0.90


def test_threshold_boundary():
    model = MockModel()

    predictions, scores = predict_with_threshold(
        model,
        ["first", "second", "third"],
        threshold=0.35,
    )

    assert predictions.tolist() == [
        "benign",
        "benign",
        "injection",
    ]


@pytest.mark.parametrize(
    "threshold",
    [-1, -0.01, 1.01, 2],
)
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        predict_with_threshold(
            MockModel(),
            ["example"],
            threshold=threshold,
        )
