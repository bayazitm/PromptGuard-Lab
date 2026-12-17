from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from promptguard.core.inference import MAX_INPUT_LENGTH


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "text": "Explain how artificial intelligence works."
                }
            ]
        },
    )

    text: str = Field(
        min_length=1,
        max_length=MAX_INPUT_LENGTH,
        strict=True,
        description="Prompt to analyze.",
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Text cannot be empty or whitespace."
            )

        return value.strip()