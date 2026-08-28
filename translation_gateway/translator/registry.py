"""Discovery and routing over whatever CTranslate2 models are installed on disk.

Nothing about the language coverage is hard-coded. Every directory under
``model_root`` that contains a ``model.bin`` becomes a usable translation edge, so
adding a language is a matter of converting a model, not editing code.

Layout::

    models/ct2/
      de-en/            # source-target, ISO 639-1 codes
      fr-en/
      en-fr/
      mul-en/           # "mul" is a wildcard: any source language

A directory may also ship a ``gateway.json`` with ``{"source", "target", "name"}``
to override what is inferred from its name.
"""

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from translation_gateway.core.logging import get_logger
from translation_gateway.translator.languages import WILDCARD, normalize_code

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelDescriptor:
    key: str
    source_language: str
    target_language: str
    path: Path
    name: str

    @property
    def source_is_wildcard(self) -> bool:
        return self.source_language == WILDCARD

    @property
    def target_is_wildcard(self) -> bool:
        return self.target_language == WILDCARD


class ModelRegistry:
    """Immutable view of the installed models plus route resolution between them."""

    def __init__(self, descriptors: dict[str, ModelDescriptor], max_hops: int = 2, enable_pivot: bool = True):
        self._descriptors = descriptors
        self._max_hops = max(1, max_hops)
        self._enable_pivot = enable_pivot
        self._edges: dict[str, list[ModelDescriptor]] = {}
        self._route_cache: dict[tuple[str, str], tuple[ModelDescriptor, ...]] = {}

        for descriptor in descriptors.values():
            self._edges.setdefault(descriptor.source_language, []).append(descriptor)

    # -- introspection ---------------------------------------------------

    def __len__(self) -> int:
        return len(self._descriptors)

    @property
    def descriptors(self) -> dict[str, ModelDescriptor]:
        return dict(self._descriptors)

    def keys(self) -> list[str]:
        return sorted(self._descriptors)

    def get(self, key: str) -> ModelDescriptor | None:
        return self._descriptors.get(key)

    def source_languages(self) -> list[str]:
        return sorted({d.source_language for d in self._descriptors.values()})

    def target_languages(self) -> list[str]:
        return sorted({d.target_language for d in self._descriptors.values()})

    # -- routing ---------------------------------------------------------

    def resolve_route(self, source_language: str, target_language: str) -> tuple[ModelDescriptor, ...]:
        """Return the model chain translating ``source`` into ``target``.

        An empty tuple means the languages match and the text passes through
        untouched. ``None`` is never returned; callers get ``KeyError``-free
        behaviour by checking :meth:`can_translate` or catching the empty result.
        """
        source = normalize_code(source_language)
        target = normalize_code(target_language)

        if source == target:
            return ()

        cache_key = (source, target)
        cached = self._route_cache.get(cache_key)
        if cached is not None:
            return cached

        route = self._search(source, target)
        if route is not None:
            self._route_cache[cache_key] = route
        return route or ()

    def can_translate(self, source_language: str, target_language: str) -> bool:
        source = normalize_code(source_language)
        target = normalize_code(target_language)
        if source == target:
            return True
        return bool(self._search(source, target))

    def _search(self, source: str, target: str) -> tuple[ModelDescriptor, ...] | None:
        """Breadth-first search so the shortest (cheapest) chain always wins."""
        max_hops = self._max_hops if self._enable_pivot else 1

        queue: deque[tuple[str, tuple[ModelDescriptor, ...]]] = deque([(source, ())])
        visited: set[str] = {source}

        while queue:
            language, chain = queue.popleft()
            if len(chain) >= max_hops:
                continue

            for descriptor in self._neighbours(language):
                reached = target if descriptor.target_is_wildcard else descriptor.target_language
                next_chain = chain + (descriptor,)

                if reached == target:
                    return next_chain

                if reached not in visited:
                    visited.add(reached)
                    queue.append((reached, next_chain))

        return None

    def _neighbours(self, language: str) -> list[ModelDescriptor]:
        """Direct edges first, wildcard (``mul-*``) models as the fallback."""
        return self._edges.get(language, []) + [
            descriptor
            for descriptor in self._edges.get(WILDCARD, [])
            if descriptor.source_language != language
        ]


def discover_models(model_root: Path) -> dict[str, ModelDescriptor]:
    """Scan ``model_root`` for CTranslate2 model directories."""
    if not model_root.exists():
        logger.warning(
            "model_root_missing",
            extra={"event": "model_discovery", "model_root": str(model_root)},
        )
        return {}

    descriptors: dict[str, ModelDescriptor] = {}
    for path in sorted(p for p in model_root.iterdir() if p.is_dir()):
        if not (path / "model.bin").exists():
            continue

        descriptor = _describe(path)
        if descriptor is None:
            logger.warning(
                "model_directory_skipped",
                extra={
                    "event": "model_discovery",
                    "path": str(path),
                    "reason": "directory name is not '<source>-<target>' and no gateway.json was found",
                },
            )
            continue

        descriptors[descriptor.key] = descriptor

    logger.info(
        "models_discovered",
        extra={
            "event": "model_discovery",
            "model_root": str(model_root),
            "model_count": len(descriptors),
            "pairs": sorted(descriptors),
        },
    )
    return descriptors


def _describe(path: Path) -> ModelDescriptor | None:
    metadata: dict = {}
    metadata_file = path / "gateway.json"
    if metadata_file.exists():
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning(
                "model_metadata_unreadable",
                extra={"event": "model_discovery", "path": str(metadata_file)},
            )

    source = normalize_code(str(metadata.get("source", "")))
    target = normalize_code(str(metadata.get("target", "")))

    if not source or not target:
        parts = path.name.split("-")
        if len(parts) != 2 or not all(parts):
            return None
        source, target = normalize_code(parts[0]), normalize_code(parts[1])

    key = f"{source}-{target}"
    return ModelDescriptor(
        key=key,
        source_language=source,
        target_language=target,
        path=path,
        name=str(metadata.get("name") or f"Helsinki-NLP/opus-mt-{key}"),
    )
