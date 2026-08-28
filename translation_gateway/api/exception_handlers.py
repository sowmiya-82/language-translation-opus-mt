from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from translation_gateway.core.exceptions import TranslationGatewayError
from translation_gateway.core.logging import get_logger

logger = get_logger(__name__)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or request.headers.get(
        "x-request-id", "unavailable"
    )


def _error(request: Request, status_code: int, error: str, message: str) -> JSONResponse:
    request_id = _request_id(request)
    return JSONResponse(
        status_code=status_code,
        content={"error": error, "message": message, "request_id": request_id},
        headers={"X-Request-ID": request_id},
    )


async def translation_error_handler(request: Request, exc: TranslationGatewayError) -> JSONResponse:
    """Map every expected gateway failure onto its declared status and error code.

    Keeping the mapping on the exception classes means route handlers stay free of
    error-translation boilerplate.
    """
    log = logger.warning if exc.status_code < 500 else logger.exception
    log(
        exc.error_code,
        extra={
            "event": exc.error_code,
            "request_id": _request_id(request),
            "path": request.url.path,
        },
    )
    return _error(request, exc.status_code, exc.error_code, str(exc))


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict) and {"error", "message"}.issubset(exc.detail):
        return _error(
            request,
            exc.status_code,
            str(exc.detail["error"]),
            str(exc.detail["message"]),
        )

    return _error(request, exc.status_code, "http_error", str(exc.detail))


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = "; ".join(
        f"{'.'.join(str(part) for part in error.get('loc', ()) if part != 'body')}: {error.get('msg')}"
        for error in exc.errors()
    )
    return _error(
        request,
        422,
        "invalid_request",
        f"Request validation failed. {details}".strip(),
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception(
        "unexpected_error",
        extra={
            "event": "unexpected_error",
            "request_id": _request_id(request),
            "path": request.url.path,
        },
    )
    return _error(request, 500, "internal_error", "An unexpected error occurred.")
