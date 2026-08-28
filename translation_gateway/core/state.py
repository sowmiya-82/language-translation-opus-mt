import time
from dataclasses import dataclass, field

from translation_gateway.core.config import Settings
from translation_gateway.translator.translator import TranslationService


@dataclass(frozen=True)
class AppState:
    settings: Settings
    translation_service: TranslationService
    started_at: float = field(default_factory=time.monotonic)

    @property
    def uptime_seconds(self) -> float:
        return round(time.monotonic() - self.started_at, 3)
