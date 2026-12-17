from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    field: str = Field(
        description="Field associated with the validation error."
    )

    type: str = Field(
        description="Machine-readable validation error type."
    )

    message: str = Field(
        description="Human-readable validation error message."
    )


class ErrorContent(BaseModel):
    code: str = Field(
        description="Machine-readable application error code."
    )

    message: str = Field(
        description="Human-readable error message."
    )

    details: list[ErrorDetail] = Field(
        default_factory=list,
        description="Additional validation error details.",
    )


class ErrorResponse(BaseModel):
    error: ErrorContent