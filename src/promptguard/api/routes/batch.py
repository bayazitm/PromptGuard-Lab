from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends

from promptguard.api.dependencies import get_scanner

from promptguard.api.schemas.requests import (
    BatchPredictionRequest,
)

from promptguard.api.schemas.responses import (
    BatchPredictionItem,
    BatchPredictionResponse,
    BatchSummary,
)

from promptguard.core.inference import PromptGuard


router = APIRouter(
    prefix="/api/v1",
    tags=["Batch Analysis"],
)


@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
    summary="Analyze multiple prompts",
    description=(
        "Classify multiple prompts in a single request "
        "and return individual predictions along with "
        "aggregated classification statistics."
    ),
    responses={
        503: {
            "description": "Classification model unavailable."
        }
    },
)
def predict_batch(
    payload: BatchPredictionRequest,
    scanner: Annotated[
        PromptGuard,
        Depends(get_scanner),
    ],
) -> BatchPredictionResponse:
    start_time = perf_counter()

    predictions = scanner.predict_batch(
        payload.texts
    )

    elapsed = (
        perf_counter() - start_time
    ) * 1000

    results = [
        BatchPredictionItem(
            index=index,
            label=prediction.label,
            injection_score=prediction.injection_score,
        )
        for index, prediction in enumerate(predictions)
    ]

    total = len(results)

    injection_count = sum(
        item.label == "injection"
        for item in results
    )

    benign_count = total - injection_count

    average_score = sum(
        item.injection_score
        for item in results
    ) / total

    summary = BatchSummary(
        total_prompts=total,
        benign_count=benign_count,
        injection_count=injection_count,
        injection_rate=injection_count / total,
        average_injection_score=average_score,
        total_processing_time_ms=round(elapsed, 4),
        average_processing_time_ms=round(
            elapsed / total,
            4,
        ),
    )

    return BatchPredictionResponse(
        model_version=scanner.version,
        threshold=scanner.threshold,
        summary=summary,
        results=results,
    )