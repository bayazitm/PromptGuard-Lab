from typing import Annotated

from fastapi import APIRouter, Depends

from promptguard.api.dependencies import get_scanner
from promptguard.api.schemas.requests import PredictionRequest
from promptguard.api.schemas.responses import PredictionResponse
from promptguard.core.inference import PromptGuard


router = APIRouter(
    prefix="/api/v1",
    tags=["Prediction"],
)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Analyze a prompt",
    description=(
        "Classify a text input as benign or injection "
        "using the trained TF-IDF classification model."
    ),
    responses={
        503: {
            "description": "Classification model unavailable."
        }
    },
)
def predict(
    payload: PredictionRequest,
    scanner: Annotated[
        PromptGuard,
        Depends(get_scanner),
    ],
) -> PredictionResponse:
    result = scanner.predict(payload.text)

    return PredictionResponse(
        label=result.label,
        injection_score=result.injection_score,
        threshold=result.threshold,
        model_version=result.model_version,
        processing_time_ms=result.processing_time_ms,
    )