"""Optional glossary-driven post-processing.

The gateway ships no domain vocabulary of its own. Point
TRANSLATION_GLOSSARY_PATH at a JSON object of {"phrase": "replacement"} to
enforce house terminology (glossaries/logistics.json holds the vocabulary this
service originally hard-coded); with no glossary configured this is a
pass-through.
"""

import json
import re
from pathlib import Path

from translation_gateway.core.logging import get_logger

logger = get_logger(__name__)


class GlossaryNormalizer:
    def __init__(self, glossary: dict[str, str] | None = None):
        self._glossary = glossary or {}
        # Longest phrases first so multi-word entries win over their own substrings.
        self._patterns = [
            (re.compile(rf"\b{re.escape(source)}\b", flags=re.IGNORECASE), replacement)
            for source, replacement in sorted(
                self._glossary.items(), key=lambda item: len(item[0]), reverse=True
            )
        ]

    @property
    def enabled(self) -> bool:
        return bool(self._patterns)

    @property
    def term_count(self) -> int:
        return len(self._patterns)

    def normalize(self, text: str) -> str:
        if not self._patterns:
            return text

        normalized = text
        for pattern, replacement in self._patterns:
            normalized = pattern.sub(replacement, normalized)
        return normalized

    @classmethod
    def from_path(cls, path: Path | None) -> "GlossaryNormalizer":
        if path is None:
            return cls()

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning(
                "glossary_unreadable",
                extra={"event": "glossary_load", "path": str(path)},
                exc_info=True,
            )
            return cls()

        if not isinstance(payload, dict):
            logger.warning(
                "glossary_invalid",
                extra={
                    "event": "glossary_load",
                    "path": str(path),
                    "reason": "expected a JSON object of phrase to replacement",
                },
            )
            return cls()

        glossary = {str(key): str(value) for key, value in payload.items() if key}
        logger.info(
            "glossary_loaded",
            extra={"event": "glossary_load", "path": str(path), "term_count": len(glossary)},
        )
        return cls(glossary)
