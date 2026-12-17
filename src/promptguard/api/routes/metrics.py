import csv
import logging

from math import isclose
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)

from promptguard.api.dependencies import get_scanner

from promptguard.api.schemas.responses import (
    ConfusionMatrixResponse,
    DatasetEvaluation,
    ModelMetricsResponse,
    PerformanceMetrics,
)

from promptguard.core.inference import PromptGuard
from promptguard.paths import REPORTS_DIR


logger = logging.getLogger("uvicorn.error")

METRICS_FILE = REPORTS_DIR / "final_test_results.csv"


router = APIRouter(
    prefix="/api/v1",
    tags=["Performance Metrics"],
)


def parse_evaluation(row):
    metrics = PerformanceMetrics(
        accuracy=row["accuracy"],
        precision=row["precision"],
        recall=row["recall"],
        f1_score=row["f1_score"],
        roc_auc=row["roc_auc"],
        average_precision=row["average_precision"],
        false_positive_rate=row["false_positive_rate"],
        false_negative_rate=row["false_negative_rate"],
    )

    matrix = ConfusionMatrixResponse(
        true_negatives=row["true_negatives"],
        false_positives=row["false_positives"],
        false_negatives=row["false_negatives"],
        true_positives=row["true_positives"],
    )

    evaluation = DatasetEvaluation(
        source=row["source"],
        samples=row["samples"],
        metrics=metrics,
        confusion_matrix=matrix,
    )

    total = (
        matrix.true_negatives
        + matrix.false_positives
        + matrix.false_negatives
        + matrix.true_positives
    )

    if total != evaluation.samples:
        raise ValueError(
            "Confusion matrix sample count mismatch."
        )

    return evaluation


def load_evaluation_results(scanner):
    config = scanner.metadata["configuration"]

    with METRICS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    evaluations = {}

    for row in rows:
        if row["model"] != config["model_name"]:
            raise ValueError("Model name mismatch.")

        if row["version"] != scanner.version:
            raise ValueError("Model version mismatch.")

        if not isclose(
            float(row["threshold"]),
            scanner.threshold,
        ):
            raise ValueError("Decision threshold mismatch.")

        source = row["source"]

        if source in evaluations:
            raise ValueError("Duplicate dataset source.")

        evaluations[source] = parse_evaluation(row)

    expected_sources = {
        "overall",
        "deepset",
        "prompt_injection_detection",
    }

    if set(evaluations) != expected_sources:
        raise ValueError(
            "Missing or unexpected dataset sources."
        )

    overall = evaluations.pop("overall")

    datasets = list(evaluations.values())

    if sum(item.samples for item in datasets) != overall.samples:
        raise ValueError("Total sample count mismatch.")

    return ModelMetricsResponse(
        model_name=config["model_name"],
        model_version=scanner.version,
        evaluation_type="held_out_test",
        decision_threshold=scanner.threshold,
        overall=overall,
        datasets=datasets,
    )


@router.get(
    "/metrics",
    response_model=ModelMetricsResponse,
    summary="Get model evaluation metrics",
    description=(
        "Retrieve held-out test performance metrics, "
        "confusion matrices and dataset-specific "
        "evaluation results."
    ),
    responses={
        503: {
            "description": "Evaluation results unavailable."
        }
    },
)
def get_metrics(
    scanner: Annotated[
        PromptGuard,
        Depends(get_scanner),
    ],
) -> ModelMetricsResponse:
    try:
        return load_evaluation_results(scanner)

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        csv.Error,
    ) as error:
        logger.exception(
            "Failed to load evaluation results."
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Evaluation results are unavailable.",
        ) from error