from dataclasses import asdict
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends

from promptguard.api.dependencies import get_explainer

from promptguard.api.schemas.requests import (
    ExplanationRequest,
)

from promptguard.api.schemas.responses import (
    ExplanationResponse,
)

from promptguard.core.explainability import (
    PromptExplainer,
)


router = APIRouter(
    prefix="/api/v1",
    tags=["Explainability"],
)


@router.post(
    "/explain",
    response_model=ExplanationResponse,
    summary="Explain a prompt classification",
    description=(
        "Analyze a prompt and return the TF-IDF features "
        "that contribute to the classification decision. "
        "Feature contributions are expressed in log-odds."
    ),
    responses={
        503: {
            "description": "Explanation engine unavailable."
        }
    },
)
def explain(
    payload: ExplanationRequest,
    explainer: Annotated[
        PromptExplainer,
        Depends(get_explainer),
    ],
) -> ExplanationResponse:
    start_time = perf_counter()

    result = explainer.explain(
        payload.text,
        top_k=payload.top_k,
    )

    elapsed = (
        perf_counter() - start_time
    ) * 1000

    return ExplanationResponse(
        **asdict(result),
        model_version=explainer.scanner.version,
        processing_time_ms=round(elapsed, 4),
    )