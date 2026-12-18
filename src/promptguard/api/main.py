import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import perf_counter

from fastapi import FastAPI, Request
from pydantic import BaseModel

from promptguard.api.dependencies import get_scanner
from promptguard.api.exception_handlers import (
    register_exception_handlers,
)
from promptguard.api.routes import (
    batch,
    explanation,
    metrics,
    model,
    prediction,
)
from promptguard.api.schemas.errors import ErrorResponse
from promptguard.api.security import configure_security
from promptguard.core.explainability import PromptExplainer
from promptguard.core.inference import PromptGuard


logger = logging.getLogger("uvicorn.error")

API_VERSION = "1.0.0"


class APIInfo(BaseModel):
    name: str
    version: str
    description: str
    documentation: str
    health: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float
    timestamp: datetime


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting PromptGuard Lab API...")

    start_time = perf_counter()

    scanner = PromptGuard()
    explainer = PromptExplainer(scanner)

    app.state.scanner = scanner
    app.state.explainer = explainer
    app.state.started_at = perf_counter()

    loading_time = perf_counter() - start_time

    logger.info(
        "Model version %s loaded successfully.",
        scanner.version,
    )

    logger.info(
        "Decision threshold: %.2f",
        scanner.threshold,
    )

    logger.info(
        "Model initialization completed in %.4f seconds.",
        loading_time,
    )

    try:
        yield
    finally:
        logger.info("Shutting down PromptGuard Lab API...")

        app.state.explainer = None
        app.state.scanner = None

        logger.info("Shutdown completed.")


api = FastAPI(
    title="PromptGuard Lab API",
    description=(
        "A machine learning-based REST API for prompt "
        "injection detection, explainable predictions, "
        "and classification analysis."
    ),
    version=API_VERSION,
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Request validation failed.",
        },
        500: {
            "model": ErrorResponse,
            "description": "Internal server error.",
        },
        503: {
            "model": ErrorResponse,
            "description": "Service unavailable.",
        },
    },
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    openapi_tags=[
        {
            "name": "System",
            "description": "API information and service health.",
        },
    ],
)


register_exception_handlers(api)


@api.get(
    "/",
    response_model=APIInfo,
    tags=["System"],
    summary="Get API information",
)
def root():
    return APIInfo(
        name="PromptGuard Lab API",
        version=API_VERSION,
        description=(
            "Machine learning-based prompt "
            "injection detection system."
        ),
        documentation="/docs",
        health="/health",
    )


@api.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check API health",
)
def health_check(request: Request):
    scanner = get_scanner(request)

    uptime = perf_counter() - request.app.state.started_at

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_version=scanner.version,
        uptime_seconds=round(uptime, 2),
        timestamp=datetime.now(timezone.utc),
    )


RATE_LIMIT_RESPONSES = {
    429: {
        "model": ErrorResponse,
        "description": "Request rate limit exceeded.",
        "headers": {
            "Retry-After": {
                "description": (
                    "Number of seconds before retrying."
                ),
                "schema": {
                    "type": "integer",
                    "minimum": 1,
                },
            },
        },
    },
}


api.include_router(
    prediction.router,
    responses=RATE_LIMIT_RESPONSES,
)

api.include_router(
    explanation.router,
    responses=RATE_LIMIT_RESPONSES,
)

api.include_router(
    batch.router,
    responses=RATE_LIMIT_RESPONSES,
)

api.include_router(
    model.router,
    responses=RATE_LIMIT_RESPONSES,
)

api.include_router(
    metrics.router,
    responses=RATE_LIMIT_RESPONSES,
)


app = configure_security(api)