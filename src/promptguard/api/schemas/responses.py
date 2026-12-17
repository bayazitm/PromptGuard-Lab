from typing import Literal

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    label: Literal["benign", "injection"]

    injection_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Uncalibrated injection classification score.",
    )

    threshold: float = Field(
        ge=0.0,
        le=1.0,
        description="Classification decision threshold.",
    )

    model_version: str

    processing_time_ms: float = Field(
        ge=0.0,
        description="Inference processing time in milliseconds.",
    )