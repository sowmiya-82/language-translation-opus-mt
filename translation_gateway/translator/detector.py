from dataclasses import dataclass

from langdetect import DetectorFactory, LangDetectException, detect_langs

from translation_gateway.core.exceptions import LanguageDetectionError
from translation_gateway.translator.languages import display_name, normalize_code

# Deterministic results across processes; langdetect is randomised by default.
DetectorFactory.seed = 0


@dataclass(frozen=True)
class DetectedLanguage:
    code: str
    confidence: float

    @property
    def name(self) -> str:
        return display_name(self.code)


class LanguageDetector:
    """Language identification for any ISO 639-1 language langdetect knows.

    The gateway no longer restricts detection to a fixed set of languages; whether
    a detected language can actually be served is decided later by the model
    registry, which keeps detection and routing independent concerns.
    """

    def __init__(self, min_confidence: float = 0.0):
        self._min_confidence = min_confidence

    def detect(self, text: str) -> DetectedLanguage:
        stripped = text.strip()
        if not stripped:
            raise LanguageDetectionError("The input is empty.")

        try:
            candidates = detect_langs(stripped)
        except LangDetectException as exc:
            raise LanguageDetectionError("The input contains no recognisable language features.") from exc

        if not candidates:
            raise LanguageDetectionError()

        best = candidates[0]
        confidence = float(best.prob)
        if confidence < self._min_confidence:
            raise LanguageDetectionError(
                f"Language detection confidence {confidence:.2f} is below the required "
                f"{self._min_confidence:.2f}."
            )

        return DetectedLanguage(code=normalize_code(best.lang), confidence=round(confidence, 4))
