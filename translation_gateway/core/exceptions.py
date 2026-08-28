class TranslationGatewayError(Exception):
    """Base error for expected gateway failures."""

    error_code = "translation_error"
    status_code = 500


class LanguageDetectionError(TranslationGatewayError):
    error_code = "language_detection_failed"
    status_code = 400

    def __init__(self, reason: str = "The source language could not be determined."):
        super().__init__(f"{reason} Pass 'source_language' explicitly to skip detection.")


class UnsupportedLanguagePairError(TranslationGatewayError):
    error_code = "unsupported_language_pair"
    status_code = 400

    def __init__(self, source_language: str, target_language: str, available: list[str] | None = None):
        self.source_language = source_language
        self.target_language = target_language
        hint = ""
        if available:
            hint = f" Installed model pairs: {', '.join(sorted(available))}."
        super().__init__(
            f"No translation route is available from '{source_language}' to '{target_language}'.{hint}"
        )


class InputTooLargeError(TranslationGatewayError):
    error_code = "input_too_large"
    status_code = 413

    def __init__(self, size: int, limit: int, unit: str = "characters"):
        super().__init__(f"Input of {size} {unit} exceeds the limit of {limit} {unit}.")


class ModelLoadingError(TranslationGatewayError):
    error_code = "model_unavailable"
    status_code = 503


class TranslationFailureError(TranslationGatewayError):
    error_code = "translation_failed"
    status_code = 503


class NoModelsAvailableError(TranslationGatewayError):
    error_code = "no_models_installed"
    status_code = 503

    def __init__(self, model_root: str):
        super().__init__(
            f"No CTranslate2 models were found under '{model_root}'. "
            "Convert at least one model first, e.g. "
            "'python scripts/convert_models.py Helsinki-NLP/opus-mt-de-en'."
        )
