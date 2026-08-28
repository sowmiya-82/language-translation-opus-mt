from uuid import uuid4

from fastapi import Request

from translation_gateway.core.state import AppState
from translation_gateway.translator.translator import TranslationService


def get_app_state(request: Request) -> AppState:
    return request.app.state.container


def get_translation_service(request: Request) -> TranslationService:
    return request.app.state.container.translation_service


def get_request_id(request: Request) -> str:
    """Honour an inbound X-Request-ID, otherwise mint one for correlation."""
    request_id = getattr(request.state, "request_id", None)
    if request_id:
        return request_id

    request_id = request.headers.get("x-request-id") or str(uuid4())
    request.state.request_id = request_id
    return request_id
