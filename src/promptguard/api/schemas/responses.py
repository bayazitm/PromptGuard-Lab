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
class FeatureContributionResponse(BaseModel):
    feature: str

    tfidf_weight: float = Field(
        ge=0.0,
        description="TF-IDF feature weight.",
    )

    coefficient: float = Field(
        description="Learned model coefficient.",
    )

    contribution: float = Field(
        description="Feature contribution in log-odds.",
    )

    direction: Literal["benign", "injection"]


class ExplanationResponse(PredictionResponse):
    intercept: float = Field(
        description="Model intercept.",
    )

    logit: float = Field(
        description="Raw decision score before sigmoid.",
    )

    total_features: int = Field(
        ge=0,
        description="Total active TF-IDF features.",
    )

    injection_features: list[FeatureContributionResponse]

    benign_features: list[FeatureContributionResponse]