"""Split long inputs into sentence-sized segments.

Two wins: segments are translated as a single CTranslate2 batch instead of one
long sequence, and no segment risks hitting ``max_decoding_length`` and being
silently truncated. Short inputs bypass segmentation entirely.
"""

import re

_SENTENCE_BOUNDARY = re.compile("(?<=[.!?\u3002\uff01\uff1f\u06d4\u0964])[\s\u3000]+")
_CLAUSE_BOUNDARY = re.compile("(?<=[,;:\uff0c\uff1b])\s+")


class Segmenter:
    def __init__(self, threshold_characters: int = 220, max_segment_characters: int = 480):
        self._threshold = max(1, threshold_characters)
        self._max_segment = max(1, max_segment_characters)

    def split(self, text: str) -> list[str]:
        stripped = text.strip()
        if not stripped:
            return []
        if len(stripped) <= self._threshold:
            return [stripped]

        segments: list[str] = []
        for sentence in _SENTENCE_BOUNDARY.split(stripped):
            sentence = sentence.strip()
            if sentence:
                segments.extend(self._enforce_limit(sentence))
        return segments or [stripped]

    def _enforce_limit(self, sentence: str) -> list[str]:
        if len(sentence) <= self._max_segment:
            return [sentence]

        chunks: list[str] = []
        buffer = ""
        for piece in self._atoms(sentence):
            candidate = f"{buffer} {piece}".strip() if buffer else piece
            if buffer and len(candidate) > self._max_segment:
                chunks.append(buffer)
                buffer = piece
            else:
                buffer = candidate
        if buffer:
            chunks.append(buffer)
        return chunks

    def _atoms(self, sentence: str) -> list[str]:
        """Prefer clause boundaries, fall back to words, then to a hard cut."""
        parts = [part for part in _CLAUSE_BOUNDARY.split(sentence) if part]
        if len(parts) > 1:
            return parts

        words = sentence.split()
        if len(words) > 1:
            return words

        return [
            sentence[index : index + self._max_segment]
            for index in range(0, len(sentence), self._max_segment)
        ]
