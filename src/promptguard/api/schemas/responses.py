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
class BatchPredictionItem(BaseModel):
    index: int = Field(ge=0)

    label: Literal["benign", "injection"]

    injection_score: float = Field(
        ge=0.0,
        le=1.0,
    )


class BatchSummary(BaseModel):
    total_prompts: int = Field(ge=1)

    benign_count: int = Field(ge=0)

    injection_count: int = Field(ge=0)

    injection_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    average_injection_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    total_processing_time_ms: float = Field(
        ge=0.0,
    )

    average_processing_time_ms: float = Field(
        ge=0.0,
    )


class BatchPredictionResponse(BaseModel):
    model_version: str

    threshold: float = Field(
        ge=0.0,
        le=1.0,
    )

    summary: BatchSummary

    results: list[BatchPredictionItem]

class TrainingDistribution(BaseModel):
    benign: int = Field(ge=0)
    injection: int = Field(ge=0)


class FeatureConfiguration(BaseModel):
    method: str
    feature_count: int = Field(ge=1)
    ngram_range: tuple[int, int]
    lowercase: bool
    normalization: str


class ModelInformationResponse(BaseModel):
    name: str
    version: str
    classifier: str

    decision_threshold: float = Field(
        ge=0.0,
        le=1.0,
    )

    classes: list[str]

    training_samples: int = Field(ge=1)

    training_distribution: TrainingDistribution

    features: FeatureConfiguration

    model_size_bytes: int = Field(ge=1)

    max_input_length: int = Field(ge=1)

    max_batch_size: int = Field(ge=1)

class ConfusionMatrixResponse(BaseModel):
    true_negatives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    true_positives: int = Field(ge=0)


class PerformanceMetrics(BaseModel):
    accuracy: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1_score: float = Field(ge=0.0, le=1.0)

    roc_auc: float = Field(ge=0.0, le=1.0)

    average_precision: float = Field(
        ge=0.0,
        le=1.0,
    )

    false_positive_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    false_negative_rate: float = Field(
        ge=0.0,
        le=1.0,
    )


class DatasetEvaluation(BaseModel):
    source: str

    samples: int = Field(ge=1)

    metrics: PerformanceMetrics

    confusion_matrix: ConfusionMatrixResponse


class ModelMetricsResponse(BaseModel):
    model_name: str

    model_version: str

    evaluation_type: Literal["held_out_test"]

    decision_threshold: float = Field(
        ge=0.0,
        le=1.0,
    )

    overall: DatasetEvaluation

    datasets: list[DatasetEvaluation]