from pydantic import BaseModel, Field

from translation_gateway.translator.translator import TranslationResult


class TimingBreakdown(BaseModel):
    detection_ms: float = Field(..., description="Time spent identifying the source language.")
    translation_ms: float = Field(..., description="Time spent inside the translation models.")
    normalization_ms: float = Field(..., description="Time spent applying the glossary.")
    total_ms: float = Field(..., description="End-to-end service time for this item.")


class TranslationResponse(BaseModel):
    request_id: str
    source_text: str
    translated_text: str

    source_language: str = Field(..., description="ISO 639-1 code of the input.")
    source_language_name: str
    target_language: str = Field(..., description="ISO 639-1 code of the output.")
    target_language_name: str

    detected: bool = Field(..., description="True when the source language was auto-detected.")
    detection_confidence: float | None = Field(
        default=None, description="Detector confidence in 0..1, null when the caller supplied the language."
    )

    route: list[str] = Field(
        default_factory=list,
        description="Model pairs applied in order. Two entries mean a pivot translation.",
    )
    models: list[str] = Field(default_factory=list, description="Underlying model names.")

    character_count: int = Field(..., ge=0)
    source_token_count: int = Field(..., ge=0)
    segment_count: int = Field(..., ge=0)
    cached: bool = Field(..., description="True when the result came from the in-process cache.")

    timing: TimingBreakdown
    # Flat convenience fields so callers can read the elapsed time without nesting.
    translation_time_ms: float = Field(..., ge=0, description="Total time taken, milliseconds.")
    translation_time_seconds: float = Field(..., ge=0, description="Total time taken, seconds.")

    @classmethod
    def from_result(cls, result: TranslationResult, request_id: str) -> "TranslationResponse":
        timings = result.timings
        return cls(
            request_id=request_id,
            source_text=result.source_text,
            translated_text=result.translated_text,
            source_language=result.source_language,
            source_language_name=result.source_language_name,
            target_language=result.target_language,
            target_language_name=result.target_language_name,
            detected=result.detected,
            detection_confidence=result.detection_confidence,
            route=result.route,
            models=result.models,
            character_count=result.character_count,
            source_token_count=result.source_token_count,
            segment_count=result.segment_count,
            cached=result.cached,
            timing=TimingBreakdown(**timings.as_dict()),
            translation_time_ms=round(timings.total_ms, 3),
            translation_time_seconds=round(timings.total_ms / 1000, 6),
        )


class BatchTranslationResponse(BaseModel):
    request_id: str
    count: int = Field(..., ge=0)
    results: list[TranslationResponse]
    translation_time_ms: float = Field(..., ge=0, description="Wall-clock time for the whole batch.")
    translation_time_seconds: float = Field(..., ge=0)


class LanguagePair(BaseModel):
    pair: str = Field(..., description="Model key, for example 'de-en'.")
    source_language: str
    source_language_name: str
    target_language: str
    target_language_name: str
    model: str
    loaded: bool = Field(..., description="True when the model is resident in memory.")


class LanguagesResponse(BaseModel):
    default_target_language: str
    pivot_enabled: bool = Field(
        ..., description="When true, unlisted pairs may still be served by chaining models."
    )
    source_languages: list[str]
    target_languages: list[str]
    pairs: list[LanguagePair]


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float
    device: str
    compute_type: str
    models_installed: int
    models_loaded: list[str]
    lazy_load: bool


class CacheStatsResponse(BaseModel):
    enabled: bool
    size: int
    capacity: int
    hits: int
    misses: int
    hit_rate: float


class StatsResponse(BaseModel):
    version: str
    uptime_seconds: float
    device: str
    compute_type: str
    beam_size: int
    inter_threads: int
    max_batch_size: int
    glossary_terms: int
    models_installed: int
    models_loaded: list[str]
    cache: CacheStatsResponse


class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str
