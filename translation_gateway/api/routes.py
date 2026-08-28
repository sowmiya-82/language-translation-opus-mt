import time

from fastapi import APIRouter, Depends, status

from translation_gateway.api.dependencies import get_app_state, get_request_id, get_translation_service
from translation_gateway.core.state import AppState
from translation_gateway.schemas.request import BatchTranslationRequest, TranslationRequest
from translation_gateway.schemas.response import (
    BatchTranslationResponse,
    CacheStatsResponse,
    ErrorResponse,
    HealthResponse,
    LanguagePair,
    LanguagesResponse,
    StatsResponse,
    TranslationResponse,
)
from translation_gateway.translator.languages import display_name
from translation_gateway.translator.translator import TranslationService

ERROR_RESPONSES: dict[int | str, dict] = {
    400: {"model": ErrorResponse, "description": "Undetectable or unsupported language."},
    413: {"model": ErrorResponse, "description": "Input exceeds the configured limits."},
    422: {"model": ErrorResponse, "description": "Malformed request body."},
    500: {"model": ErrorResponse, "description": "Unexpected failure."},
    503: {"model": ErrorResponse, "description": "A required model could not be loaded."},
}

router = APIRouter()

# Routes are declared as `def`, not `async def`, so FastAPI runs them in its
# worker threadpool. Model inference is CPU-bound C++ that releases the GIL, so
# this keeps the event loop responsive and lets requests genuinely overlap.


@router.post(
    "/v1/translate",
    response_model=TranslationResponse,
    responses=ERROR_RESPONSES,
    summary="Translate a single text",
    tags=["translation"],
)
def translate(
    payload: TranslationRequest,
    request_id: str = Depends(get_request_id),
    service: TranslationService = Depends(get_translation_service),
) -> TranslationResponse:
    """Translate one input and report the translated text plus the time taken."""
    result = service.translate(
        payload.text,
        request_id=request_id,
        source_language=payload.source_language,
        target_language=payload.target_language,
    )
    return TranslationResponse.from_result(result, request_id)


@router.post(
    "/v1/translate/batch",
    response_model=BatchTranslationResponse,
    responses=ERROR_RESPONSES,
    summary="Translate many texts in one call",
    tags=["translation"],
)
def translate_batch(
    payload: BatchTranslationRequest,
    request_id: str = Depends(get_request_id),
    service: TranslationService = Depends(get_translation_service),
) -> BatchTranslationResponse:
    """Texts sharing a source language are translated in a single model call."""
    started = time.perf_counter()
    results = service.translate_many(
        payload.texts,
        request_id=request_id,
        source_language=payload.source_language,
        target_language=payload.target_language,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000

    return BatchTranslationResponse(
        request_id=request_id,
        count=len(results),
        results=[TranslationResponse.from_result(result, request_id) for result in results],
        translation_time_ms=round(elapsed_ms, 3),
        translation_time_seconds=round(elapsed_ms / 1000, 6),
    )


@router.post(
    "/translate",
    response_model=TranslationResponse,
    responses=ERROR_RESPONSES,
    summary="Translate a single text (legacy path)",
    description="Kept for backwards compatibility. Prefer POST /v1/translate.",
    deprecated=True,
    tags=["translation"],
)
def translate_legacy(
    payload: TranslationRequest,
    request_id: str = Depends(get_request_id),
    service: TranslationService = Depends(get_translation_service),
) -> TranslationResponse:
    return translate(payload, request_id=request_id, service=service)


@router.get(
    "/v1/languages",
    response_model=LanguagesResponse,
    summary="List installed language pairs",
    tags=["metadata"],
)
def languages(state: AppState = Depends(get_app_state)) -> LanguagesResponse:
    service = state.translation_service
    registry = service.registry
    loaded = set(service.loader.loaded_keys)

    return LanguagesResponse(
        default_target_language=state.settings.default_target_language,
        pivot_enabled=state.settings.enable_pivot,
        source_languages=registry.source_languages(),
        target_languages=registry.target_languages(),
        pairs=[
            LanguagePair(
                pair=descriptor.key,
                source_language=descriptor.source_language,
                source_language_name=display_name(descriptor.source_language),
                target_language=descriptor.target_language,
                target_language_name=display_name(descriptor.target_language),
                model=descriptor.name,
                loaded=descriptor.key in loaded,
            )
            for descriptor in sorted(registry.descriptors.values(), key=lambda d: d.key)
        ],
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness and readiness probe",
    tags=["operations"],
)
def health(state: AppState = Depends(get_app_state)) -> HealthResponse:
    service = state.translation_service
    installed = len(service.registry)

    return HealthResponse(
        status="ok" if installed else "degraded",
        version=state.settings.app_version,
        uptime_seconds=state.uptime_seconds,
        device=state.settings.device,
        compute_type=state.settings.compute_type,
        models_installed=installed,
        models_loaded=service.loader.loaded_keys,
        lazy_load=state.settings.lazy_load,
    )


@router.get(
    "/v1/stats",
    response_model=StatsResponse,
    summary="Runtime configuration and cache counters",
    tags=["operations"],
)
def stats(state: AppState = Depends(get_app_state)) -> StatsResponse:
    service = state.translation_service
    settings = state.settings
    cache = service.cache.stats()

    return StatsResponse(
        version=settings.app_version,
        uptime_seconds=state.uptime_seconds,
        device=settings.device,
        compute_type=settings.compute_type,
        beam_size=settings.beam_size,
        inter_threads=settings.inter_threads,
        max_batch_size=settings.max_batch_size,
        glossary_terms=service.normalizer.term_count,
        models_installed=len(service.registry),
        models_loaded=service.loader.loaded_keys,
        cache=CacheStatsResponse(
            enabled=service.cache.enabled,
            size=cache.size,
            capacity=cache.capacity,
            hits=cache.hits,
            misses=cache.misses,
            hit_rate=cache.hit_rate,
        ),
    )


@router.post(
    "/v1/cache/clear",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Drop every cached translation",
    tags=["operations"],
)
def clear_cache(service: TranslationService = Depends(get_translation_service)) -> None:
    service.cache.clear()
