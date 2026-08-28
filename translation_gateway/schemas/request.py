from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class TranslationRequest(BaseModel):
    """A single translation request.

    ``text`` is the canonical field; ``query`` is accepted as an alias so existing
    clients of the previous API keep working unchanged.
    """

    text: str = Field(
        ...,
        min_length=1,
        description="The text to translate.",
        examples=["Wo ist meine Sendung?"],
    )
    source_language: str | None = Field(
        default=None,
        description="ISO 639-1 code of the input. Omit to auto-detect (costs a few ms).",
        examples=["de"],
    )
    target_language: str | None = Field(
        default=None,
        description="ISO 639-1 code to translate into. Defaults to the server's configured target.",
        examples=["en"],
    )

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "example": {"text": "Wo ist meine Sendung?", "target_language": "en"}
        },
    }

    @model_validator(mode="before")
    @classmethod
    def _accept_query_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "text" not in data and "query" in data:
            data = {**data, "text": data["query"]}
        return data

    @field_validator("source_language", "target_language")
    @classmethod
    def _normalize_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        return normalized or None


class BatchTranslationRequest(BaseModel):
    """Translate many texts in one call.

    Items sharing a source language are translated in a single batched model call,
    which is substantially faster than the equivalent sequence of single requests.
    """

    texts: list[str] = Field(
        ...,
        min_length=1,
        description="The texts to translate.",
        examples=[["Wo ist meine Sendung?", "Comment allez-vous ?"]],
    )
    source_language: str | None = Field(
        default=None,
        description="Applies to every item. Omit to auto-detect each item separately.",
    )
    target_language: str | None = Field(
        default=None,
        description="ISO 639-1 code to translate into. Defaults to the server's configured target.",
    )

    @field_validator("texts")
    @classmethod
    def _reject_blank_items(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("texts must not contain empty items")
        return value

    @field_validator("source_language", "target_language")
    @classmethod
    def _normalize_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        return normalized or None
