"""Language-agnostic translation orchestration.

The service composes four independent steps: detect (only when the caller did not
say), route (the registry decides which models to chain), translate (one batched
CTranslate2 call per hop), post-process (optional glossary). Every step is timed
and reported back to the caller.
"""

import time
from dataclasses import dataclass, field

from translation_gateway.core.config import Settings
from translation_gateway.core.exceptions import (
    InputTooLargeError,
    NoModelsAvailableError,
    TranslationFailureError,
    UnsupportedLanguagePairError,
)
from translation_gateway.core.logging import get_logger
from translation_gateway.translator.cache import TranslationCache
from translation_gateway.translator.detector import LanguageDetector
from translation_gateway.translator.languages import display_name, normalize_code, target_token
from translation_gateway.translator.loader import LoadedModel, ModelLoader
from translation_gateway.translator.normalizer import GlossaryNormalizer
from translation_gateway.translator.registry import ModelDescriptor, ModelRegistry
from translation_gateway.translator.segmenter import Segmenter

logger = get_logger(__name__)


@dataclass(frozen=True)
class Timings:
    detection_ms: float = 0.0
    translation_ms: float = 0.0
    normalization_ms: float = 0.0
    total_ms: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "detection_ms": round(self.detection_ms, 3),
            "translation_ms": round(self.translation_ms, 3),
            "normalization_ms": round(self.normalization_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


@dataclass(frozen=True)
class TranslationResult:
    source_text: str
    translated_text: str
    source_language: str
    target_language: str
    detected: bool
    detection_confidence: float | None
    route: list[str]
    models: list[str]
    source_token_count: int
    segment_count: int
    character_count: int
    cached: bool
    timings: Timings = field(default_factory=Timings)

    @property
    def source_language_name(self) -> str:
        return display_name(self.source_language)

    @property
    def target_language_name(self) -> str:
        return display_name(self.target_language)


class TranslationService:
    def __init__(
        self,
        settings: Settings,
        registry: ModelRegistry,
        loader: ModelLoader,
        normalizer: GlossaryNormalizer | None = None,
    ):
        self._settings = settings
        self._registry = registry
        self._loader = loader
        self._detector = LanguageDetector(settings.detection_min_confidence)
        self._normalizer = normalizer or GlossaryNormalizer()
        self._segmenter = Segmenter(
            settings.segment_threshold_characters, settings.max_segment_characters
        )
        self._cache = TranslationCache(settings.cache_size)

    # -- accessors -------------------------------------------------------

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @property
    def cache(self) -> TranslationCache:
        return self._cache

    @property
    def normalizer(self) -> GlossaryNormalizer:
        return self._normalizer

    @property
    def loader(self) -> ModelLoader:
        return self._loader

    # -- public API ------------------------------------------------------

    def translate(
        self,
        text: str,
        request_id: str,
        source_language: str | None = None,
        target_language: str | None = None,
    ) -> TranslationResult:
        return self.translate_many(
            [text],
            request_id=request_id,
            source_language=source_language,
            target_language=target_language,
        )[0]

    def translate_many(
        self,
        texts: list[str],
        request_id: str,
        source_language: str | None = None,
        target_language: str | None = None,
    ) -> list[TranslationResult]:
        """Translate a batch, collapsing items that share a route into one model call."""
        started = time.perf_counter()

        if len(texts) > self._settings.max_batch_items:
            raise InputTooLargeError(len(texts), self._settings.max_batch_items, unit="items")
        for text in texts:
            if len(text) > self._settings.max_input_characters:
                raise InputTooLargeError(len(text), self._settings.max_input_characters)

        target = normalize_code(target_language or self._settings.default_target_language)

        detection_started = time.perf_counter()
        resolved = [self._resolve_source(text, source_language) for text in texts]
        detection_ms = (time.perf_counter() - detection_started) * 1000
        # Detection cost is shared across the batch; attribute it evenly per item.
        detection_share = detection_ms / len(texts) if texts else 0.0

        results: list[TranslationResult | None] = [None] * len(texts)
        groups: dict[str, list[int]] = {}

        for index, (text, source) in enumerate(zip(texts, resolved)):
            cached = self._cache.get(self._cache_key(text, source.code, target))
            if cached is not None:
                results[index] = self._finalize(
                    cached,
                    detected=source.detected,
                    confidence=source.confidence,
                    cached=True,
                    detection_ms=detection_share,
                    started=started,
                )
                continue
            groups.setdefault(source.code, []).append(index)

        for source_code, indices in groups.items():
            route = self._route(source_code, target)
            group_texts = [texts[index] for index in indices]

            translation_started = time.perf_counter()
            translated, token_counts, segment_counts = self._run_route(group_texts, route, target)
            translation_ms = (time.perf_counter() - translation_started) * 1000
            translation_share = translation_ms / len(indices)

            normalization_started = time.perf_counter()
            normalized = [self._normalizer.normalize(item) for item in translated]
            normalization_ms = (time.perf_counter() - normalization_started) * 1000
            normalization_share = normalization_ms / len(indices)

            for offset, index in enumerate(indices):
                payload = _CachedTranslation(
                    source_text=texts[index],
                    translated_text=normalized[offset],
                    source_language=source_code,
                    target_language=target,
                    route=[descriptor.key for descriptor in route],
                    models=[descriptor.name for descriptor in route],
                    source_token_count=token_counts[offset],
                    segment_count=segment_counts[offset],
                    translation_ms=translation_share,
                    normalization_ms=normalization_share,
                )
                self._cache.put(self._cache_key(texts[index], source_code, target), payload)
                results[index] = self._finalize(
                    payload,
                    detected=resolved[index].detected,
                    confidence=resolved[index].confidence,
                    cached=False,
                    detection_ms=detection_share,
                    started=started,
                )

            logger.info(
                "translation_completed",
                extra={
                    "event": "translation_completed",
                    "request_id": request_id,
                    "source_language": source_code,
                    "target_language": target,
                    "route": [descriptor.key for descriptor in route],
                    "item_count": len(indices),
                    "translation_latency_ms": round(translation_ms, 3),
                },
            )

        return [result for result in results if result is not None]

    # -- internals -------------------------------------------------------

    def _resolve_source(self, text: str, source_language: str | None) -> "_ResolvedSource":
        if source_language:
            return _ResolvedSource(normalize_code(source_language), detected=False, confidence=None)

        detected = self._detector.detect(text)
        return _ResolvedSource(detected.code, detected=True, confidence=detected.confidence)

    def _route(self, source: str, target: str) -> tuple[ModelDescriptor, ...]:
        if source == target:
            return ()

        # Distinguish "nothing is installed" from "this particular pair is missing";
        # on a fresh deployment the former is the far more likely mistake.
        if not len(self._registry):
            raise NoModelsAvailableError(str(self._settings.model_root))

        route = self._registry.resolve_route(source, target)
        if not route:
            raise UnsupportedLanguagePairError(source, target, self._registry.keys())
        return route

    def _run_route(
        self,
        texts: list[str],
        route: tuple[ModelDescriptor, ...],
        target: str,
    ) -> tuple[list[str], list[int], list[int]]:
        """Push every text through every hop with a single batch call per hop."""
        segments: list[str] = []
        offsets: list[tuple[int, int]] = []
        for text in texts:
            pieces = self._segmenter.split(text) or [""]
            offsets.append((len(segments), len(segments) + len(pieces)))
            segments.extend(pieces)

        segment_counts = [end - start for start, end in offsets]

        if not route:
            # Source equals target: pass the text through untouched.
            return list(texts), [0] * len(texts), segment_counts

        token_counts = [0] * len(texts)
        current = segments

        for hop_index, descriptor in enumerate(route):
            model = self._loader.get(descriptor)
            # all_special_tokens rebuilds a list on every access; hoist it per hop.
            special = frozenset(model.tokenizer.all_special_tokens)
            prefix = target_token(target) if descriptor.target_is_wildcard else None
            token_batch = [self._encode(model, segment, prefix) for segment in current]

            if hop_index == 0:
                for text_index, (start, end) in enumerate(offsets):
                    token_counts[text_index] = sum(
                        self._countable_tokens(tokens, special) for tokens in token_batch[start:end]
                    )

            current = self._infer(model, token_batch, special)

        joined = [
            " ".join(part for part in current[start:end] if part).strip()
            for start, end in offsets
        ]
        return joined, token_counts, segment_counts

    @staticmethod
    def _encode(model: LoadedModel, text: str, prefix: str | None) -> list[str]:
        tokens = model.tokenizer.convert_ids_to_tokens(
            model.tokenizer.encode(text, add_special_tokens=True)
        )
        if prefix:
            tokens = [prefix] + tokens
        return tokens

    @staticmethod
    def _countable_tokens(tokens: list[str], special: frozenset[str]) -> int:
        return sum(1 for token in tokens if token not in special and not token.startswith(">>"))

    def _infer(
        self,
        model: LoadedModel,
        token_batch: list[list[str]],
        special: frozenset[str],
    ) -> list[str]:
        """One CTranslate2 call for the whole batch.

        No mutex is taken here: ctranslate2.Translator is thread-safe and its own
        inter_threads setting governs parallelism, so concurrent requests overlap
        instead of queueing behind a lock.
        """
        try:
            results = model.translator.translate_batch(
                token_batch,
                beam_size=self._settings.beam_size,
                max_decoding_length=self._settings.max_decoding_length,
                max_batch_size=self._settings.max_batch_size,
                replace_unknowns=True,
            )
        except Exception as exc:
            raise TranslationFailureError(
                f"Translation failed for model {model.name}."
            ) from exc

        decoded: list[str] = []
        for result in results:
            tokens = [
                token
                for token in result.hypotheses[0]
                if token not in special and not token.startswith(">>")
            ]
            decoded.append(model.tokenizer.convert_tokens_to_string(tokens).strip())
        return decoded

    def _finalize(
        self,
        payload: "_CachedTranslation",
        detected: bool,
        confidence: float | None,
        cached: bool,
        detection_ms: float,
        started: float,
    ) -> TranslationResult:
        total_ms = (time.perf_counter() - started) * 1000
        return TranslationResult(
            source_text=payload.source_text,
            translated_text=payload.translated_text,
            source_language=payload.source_language,
            target_language=payload.target_language,
            detected=detected,
            detection_confidence=confidence,
            route=payload.route,
            models=payload.models,
            source_token_count=payload.source_token_count,
            segment_count=payload.segment_count,
            character_count=len(payload.source_text),
            cached=cached,
            timings=Timings(
                detection_ms=detection_ms,
                translation_ms=0.0 if cached else payload.translation_ms,
                normalization_ms=0.0 if cached else payload.normalization_ms,
                total_ms=total_ms,
            ),
        )

    @staticmethod
    def _cache_key(text: str, source: str, target: str) -> tuple:
        return (source, target, text)


@dataclass(frozen=True)
class _ResolvedSource:
    code: str
    detected: bool
    confidence: float | None


@dataclass(frozen=True)
class _CachedTranslation:
    source_text: str
    translated_text: str
    source_language: str
    target_language: str
    route: list[str]
    models: list[str]
    source_token_count: int
    segment_count: int
    translation_ms: float
    normalization_ms: float
