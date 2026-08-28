"""Lazy, thread-safe loading of CTranslate2 translators and their tokenizers.

Models are opened on first use rather than at startup. With a handful of
installed pairs that keeps boot near-instant and memory proportional to the
languages actually requested; ``TRANSLATION_PRELOAD_PAIRS`` (or
``TRANSLATION_LAZY_LOAD=false``) restores eager loading for latency-sensitive
deployments.
"""

import time
from dataclasses import dataclass
from threading import Lock

import ctranslate2
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from translation_gateway.core.config import Settings
from translation_gateway.core.exceptions import ModelLoadingError
from translation_gateway.core.logging import get_logger
from translation_gateway.translator.registry import ModelDescriptor, ModelRegistry

logger = get_logger(__name__)


@dataclass(frozen=True)
class LoadedModel:
    descriptor: ModelDescriptor
    tokenizer: PreTrainedTokenizerBase
    translator: ctranslate2.Translator

    @property
    def key(self) -> str:
        return self.descriptor.key

    @property
    def name(self) -> str:
        return self.descriptor.name


class ModelLoader:
    def __init__(self, settings: Settings, registry: ModelRegistry):
        self._settings = settings
        self._registry = registry
        self._models: dict[str, LoadedModel] = {}
        self._registry_lock = Lock()
        self._key_locks: dict[str, Lock] = {}

    @property
    def loaded_keys(self) -> list[str]:
        return sorted(self._models)

    def get(self, descriptor: ModelDescriptor) -> LoadedModel:
        """Return the loaded model, loading it on first request.

        Double-checked locking keeps the fast path lock-free while guaranteeing a
        model is only ever constructed once, even under concurrent first hits.
        """
        model = self._models.get(descriptor.key)
        if model is not None:
            return model

        with self._registry_lock:
            key_lock = self._key_locks.setdefault(descriptor.key, Lock())

        with key_lock:
            model = self._models.get(descriptor.key)
            if model is not None:
                return model

            model = self._load(descriptor)
            self._models[descriptor.key] = model
            return model

    def preload(self, keys: list[str]) -> list[str]:
        loaded: list[str] = []
        for key in keys:
            descriptor = self._registry.get(key)
            if descriptor is None:
                logger.warning(
                    "preload_pair_not_installed",
                    extra={"event": "model_preload", "model_key": key},
                )
                continue
            self.get(descriptor)
            loaded.append(key)
        return loaded

    def _load(self, descriptor: ModelDescriptor) -> LoadedModel:
        started = time.perf_counter()
        logger.info(
            "loading_translation_model",
            extra={
                "event": "model_loading",
                "model_key": descriptor.key,
                "model_name": descriptor.name,
                "model_path": str(descriptor.path),
                "device": self._settings.device,
                "compute_type": self._settings.compute_type,
            },
        )

        try:
            tokenizer_source = (
                str(descriptor.path) if self._has_local_tokenizer(descriptor) else descriptor.name
            )
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
            translator = ctranslate2.Translator(
                str(descriptor.path),
                device=self._settings.device,
                device_index=list(self._settings.device_index),
                compute_type=self._settings.compute_type,
                inter_threads=self._settings.inter_threads,
                intra_threads=self._settings.intra_threads,
            )
        except Exception as exc:
            raise ModelLoadingError(
                f"Failed to load translation model '{descriptor.name}' from '{descriptor.path}'."
            ) from exc

        model = LoadedModel(descriptor=descriptor, tokenizer=tokenizer, translator=translator)

        if self._settings.warmup:
            self._warmup(model)

        logger.info(
            "translation_model_ready",
            extra={
                "event": "model_loaded",
                "model_key": descriptor.key,
                "model_name": descriptor.name,
                "load_time_ms": int((time.perf_counter() - started) * 1000),
            },
        )
        return model

    def _warmup(self, model: LoadedModel) -> None:
        """One throwaway pass so the first real request does not pay allocation cost."""
        try:
            tokens = model.tokenizer.convert_ids_to_tokens(
                model.tokenizer.encode("warmup", add_special_tokens=True)
            )
            model.translator.translate_batch([tokens], beam_size=1, max_decoding_length=8)
        except Exception:
            logger.warning(
                "model_warmup_failed",
                extra={"event": "model_warmup", "model_key": model.key},
                exc_info=True,
            )

    def unload_all(self) -> None:
        with self._registry_lock:
            self._models.clear()

    @staticmethod
    def _has_local_tokenizer(descriptor: ModelDescriptor) -> bool:
        return (descriptor.path / "tokenizer_config.json").exists() or (
            descriptor.path / "source.spm"
        ).exists()
