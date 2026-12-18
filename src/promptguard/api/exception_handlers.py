import logging
from collections.abc import Mapping

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from promptguard.api.schemas.errors import (
    ErrorContent,
    ErrorDetail,
    ErrorResponse,
)


logger = logging.getLogger("uvicorn.error")


HTTP_ERRORS = {
    400: (
        "BAD_REQUEST",
        "The request could not be processed.",
    ),
    401: (
        "UNAUTHORIZED",
        "Authentication is required.",
    ),
    403: (
        "FORBIDDEN",
        "Access to this resource is forbidden.",
    ),
    404: (
        "NOT_FOUND",
        "The requested resource was not found.",
    ),
    405: (
        "METHOD_NOT_ALLOWED",
        "The HTTP method is not allowed for this resource.",
    ),
    413: (
        "PAYLOAD_TOO_LARGE",
        "The request payload is too large.",
    ),
    422: (
        "VALIDATION_ERROR",
        "Request validation failed.",
    ),
    429: (
        "RATE_LIMIT_EXCEEDED",
        "Too many requests. Please try again later.",
    ),
    500: (
        "INTERNAL_SERVER_ERROR",
        "An unexpected server error occurred.",
    ),
    503: (
        "SERVICE_UNAVAILABLE",
        "The requested service is temporarily unavailable.",
    ),
}


VALIDATION_MESSAGES = {
    "missing": "This field is required.",
    "string_type": "Input must be a string.",
    "string_too_short": "Text cannot be empty.",
    "string_too_long": "Text exceeds the maximum allowed length.",
    "int_type": "Input must be an integer.",
    "int_parsing": "Input must be a valid integer.",
    "greater_than_equal": "Value is below the minimum allowed.",
    "less_than_equal": "Value exceeds the maximum allowed.",
    "list_type": "Input must be a list.",
    "too_short": "The list contains too few items.",
    "too_long": "The list contains too many items.",
    "extra_forbidden": "Additional fields are not permitted.",
    "json_invalid": "The request contains invalid JSON.",
    "model_attributes_type": "A JSON object is required.",
    "value_error": "Invalid input.",
}


ALLOWED_FIELDS = {
    "text",
    "texts",
    "top_k",
}


def create_error_response(
    status_code: int,
    code: str,
    message: str,
    details: list[ErrorDetail] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    response = ErrorResponse(
        error=ErrorContent(
            code=code,
            message=message,
            details=details or [],
        )
    )

    return JSONResponse(
        status_code=status_code,
        content=response.model_dump(mode="json"),
        headers=headers,
    )


def get_error_field(location: tuple) -> str:
    field = "body"

    for part in location:
        if isinstance(part, str) and part in ALLOWED_FIELDS:
            field = part

        elif isinstance(part, int) and field == "texts":
            field = f"texts[{part}]"

    return field


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    details = []

    for error in exc.errors():
        error_type = error.get("type", "validation_error")

        field = get_error_field(
            error.get("loc", ())
        )

        message = VALIDATION_MESSAGES.get(
            error_type,
            "Invalid input.",
        )

        details.append(
            ErrorDetail(
                field=field,
                type=error_type,
                message=message,
            )
        )

    return create_error_response(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        code="VALIDATION_ERROR",
        message="Request validation failed.",
        details=details,
    )


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    code, message = HTTP_ERRORS.get(
        exc.status_code,
        (
            "HTTP_ERROR",
            "The request could not be completed.",
        ),
    )

    return create_error_response(
        status_code=exc.status_code,
        code=code,
        message=message,
        headers=exc.headers,
    )


async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    logger.error(
        "Unhandled API exception: method=%s exception=%s",
        request.method,
        type(exc).__name__,
    )

    return create_error_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected server error occurred.",
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(
        RequestValidationError,
        validation_exception_handler,
    )

    app.add_exception_handler(
        StarletteHTTPException,
        http_exception_handler,
    )

    app.add_exception_handler(
        Exception,
        unexpected_exception_handler,
    )