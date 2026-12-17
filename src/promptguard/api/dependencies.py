from fastapi import HTTPException, Request, status

from promptguard.core.inference import PromptGuard
from promptguard.core.explainability import PromptExplainer


def get_scanner(request: Request) -> PromptGuard:
    scanner = getattr(
        request.app.state,
        "scanner",
        None,
    )

    if scanner is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Classification model is unavailable.",
        )

    return scanner


def get_explainer(request: Request) -> PromptExplainer:
    explainer = getattr(
        request.app.state,
        "explainer",
        None,
    )

    if explainer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Explanation engine is unavailable.",
        )

    return explainer