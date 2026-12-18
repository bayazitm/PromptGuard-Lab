from typing import Annotated

from fastapi import APIRouter, Depends

from promptguard.api.dependencies import get_scanner

from promptguard.api.schemas.responses import (
    FeatureConfiguration,
    ModelInformationResponse,
    TrainingDistribution,
)

from promptguard.core.inference import (
    PromptGuard,
    MAX_BATCH_SIZE,
    MAX_INPUT_LENGTH,
)


router = APIRouter(
    prefix="/api/v1",
    tags=["Model Information"],
)


@router.get(
    "/model",
    response_model=ModelInformationResponse,
    summary="Get model information",
    description=(
        "Retrieve the active model configuration, "
        "training statistics, feature extraction settings "
        "and inference limits."
    ),
    responses={
        503: {
            "description": "Classification model unavailable."
        }
    },
)
def get_model_information(
    scanner: Annotated[
        PromptGuard,
        Depends(get_scanner),
    ],
) -> ModelInformationResponse:
    metadata = scanner.metadata

    config = metadata["configuration"]

    vectorizer = scanner.model.named_steps["tfidf"]

    distribution = metadata["training_distribution"]

    features = FeatureConfiguration(
        method=config["feature_type"],
        feature_count=len(vectorizer.vocabulary_),
        ngram_range=vectorizer.ngram_range,
        lowercase=vectorizer.lowercase,
        normalization=vectorizer.norm,
    )

    training_distribution = TrainingDistribution(
        benign=distribution["benign"],
        injection=distribution["injection"],
    )

    return ModelInformationResponse(
        name=config["model_name"],
        version=scanner.version,
        classifier=config["classifier"],
        decision_threshold=scanner.threshold,
        classes=scanner.model.classes_.tolist(),
        training_samples=metadata["training_samples"],
        training_distribution=training_distribution,
        features=features,
        model_size_bytes=metadata["artifact"]["size_bytes"],
        max_input_length=MAX_INPUT_LENGTH,
        max_batch_size=MAX_BATCH_SIZE,
    )