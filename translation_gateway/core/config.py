import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import ctranslate2


def _env_str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_str(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_list(name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    raw = _env_str(name)
    if not raw:
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Runtime configuration. Every field is overridable through the environment."""

    # Model storage / execution
    model_root: Path
    device: str
    device_index: tuple[int, ...]
    compute_type: str
    inter_threads: int
    intra_threads: int

    # Decoding
    beam_size: int
    max_decoding_length: int
    max_batch_size: int

    # Language behaviour
    default_target_language: str
    enable_pivot: bool
    max_route_hops: int
    detection_min_confidence: float

    # Loading strategy
    lazy_load: bool
    preload_pairs: tuple[str, ...]
    warmup: bool

    # Input limits
    max_input_characters: int
    max_batch_items: int
    segment_threshold_characters: int
    max_segment_characters: int

    # Caching
    cache_size: int

    # Post-processing
    glossary_path: Path | None

    # Serving
    cors_origins: tuple[str, ...]
    gzip_minimum_size: int
    log_level: str

    # Metadata
    app_name: str = field(default="Translation Gateway API")
    app_version: str = field(default="2.0.0")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    device = _resolve_device(_env_str("TRANSLATION_DEVICE", "auto").lower())

    compute_type = _env_str("TRANSLATION_COMPUTE_TYPE")
    if not compute_type:
        compute_type = "int8_float16" if device == "cuda" else "int8"

    glossary_raw = _env_str("TRANSLATION_GLOSSARY_PATH")
    glossary_path = Path(glossary_raw).resolve() if glossary_raw else None

    return Settings(
        model_root=Path(_env_str("TRANSLATION_MODEL_ROOT", "models/ct2")).resolve(),
        device=device,
        device_index=tuple(int(i) for i in _env_list("TRANSLATION_DEVICE_INDEX", ("0",))),
        compute_type=compute_type,
        inter_threads=_env_int("TRANSLATION_INTER_THREADS", _default_inter_threads(device)),
        intra_threads=_env_int("TRANSLATION_INTRA_THREADS", 0),
        beam_size=_env_int("TRANSLATION_BEAM_SIZE", 2),
        max_decoding_length=_env_int("TRANSLATION_MAX_DECODING_LENGTH", 256),
        max_batch_size=_env_int("TRANSLATION_MAX_BATCH_SIZE", 32),
        default_target_language=_env_str("TRANSLATION_DEFAULT_TARGET", "en").lower(),
        enable_pivot=_env_bool("TRANSLATION_ENABLE_PIVOT", True),
        max_route_hops=_env_int("TRANSLATION_MAX_ROUTE_HOPS", 2),
        detection_min_confidence=_env_float("TRANSLATION_DETECTION_MIN_CONFIDENCE", 0.0),
        lazy_load=_env_bool("TRANSLATION_LAZY_LOAD", True),
        preload_pairs=_env_list("TRANSLATION_PRELOAD_PAIRS"),
        warmup=_env_bool("TRANSLATION_WARMUP", True),
        max_input_characters=_env_int("TRANSLATION_MAX_INPUT_CHARACTERS", 20000),
        max_batch_items=_env_int("TRANSLATION_MAX_BATCH_ITEMS", 64),
        segment_threshold_characters=_env_int("TRANSLATION_SEGMENT_THRESHOLD", 220),
        max_segment_characters=_env_int("TRANSLATION_MAX_SEGMENT_CHARACTERS", 480),
        cache_size=_env_int("TRANSLATION_CACHE_SIZE", 2048),
        glossary_path=glossary_path,
        cors_origins=_env_list("TRANSLATION_CORS_ORIGINS", ("*",)),
        gzip_minimum_size=_env_int("TRANSLATION_GZIP_MINIMUM_SIZE", 1024),
        log_level=_env_str("LOG_LEVEL", "INFO").upper(),
    )


def _default_inter_threads(device: str) -> int:
    if device == "cuda":
        return 1
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def _resolve_device(configured_device: str) -> str:
    if configured_device != "auto":
        return configured_device

    try:
        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cpu"
