import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import ORJSONResponse

from translation_gateway.api.exception_handlers import (
    http_exception_handler,
    translation_error_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from translation_gateway.api.routes import router
from translation_gateway.core.config import get_settings
from translation_gateway.core.exceptions import TranslationGatewayError
from translation_gateway.core.logging import configure_logging, get_logger
from translation_gateway.core.state import AppState
from translation_gateway.translator.loader import ModelLoader
from translation_gateway.translator.normalizer import GlossaryNormalizer
from translation_gateway.translator.registry import ModelRegistry, discover_models
from translation_gateway.translator.translator import TranslationService

logger = get_logger(__name__)

DESCRIPTION = """
A general-purpose translation API.

Send text, get the translation back with the time it took. The source language is
detected automatically unless you name it, and any language pair backed by an
installed model is served, including pairs reached by pivoting through a shared
language.

* `POST /v1/translate` - one text in, translation and timings out
* `POST /v1/translate/batch` - many texts in one batched model call
* `GET /v1/languages` - which pairs this deployment can serve
* `GET /health`, `GET /v1/stats` - operational visibility
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)

    try:
        descriptors = discover_models(settings.model_root)
        registry = ModelRegistry(
            descriptors,
            max_hops=settings.max_route_hops,
            enable_pivot=settings.enable_pivot,
        )
        loader = ModelLoader(settings, registry)

        # Startup stays fast by default: models load on first use. Eager loading is
        # opt-in for deployments that would rather pay the cost up front.
        if not settings.lazy_load:
            loader.preload(registry.keys())
        elif settings.preload_pairs:
            loader.preload(list(settings.preload_pairs))

        app.state.container = AppState(
            settings=settings,
            translation_service=TranslationService(
                settings=settings,
                registry=registry,
                loader=loader,
                normalizer=GlossaryNormalizer.from_path(settings.glossary_path),
            ),
        )

        if not descriptors:
            logger.warning(
                "no_models_installed",
                extra={"event": "startup", "model_root": str(settings.model_root)},
            )

        logger.info(
            "application_started",
            extra={
                "event": "startup",
                "device": settings.device,
                "compute_type": settings.compute_type,
                "installed_pairs": registry.keys(),
                "loaded_pairs": loader.loaded_keys,
                "lazy_load": settings.lazy_load,
            },
        )
        yield
    except Exception:
        logger.exception("application_startup_failed", extra={"event": "startup_error"})
        raise
    finally:
        logger.info("application_stopped", extra={"event": "shutdown"})


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=DESCRIPTION,
        lifespan=lifespan,
        # orjson serialises several times faster than the stdlib encoder, which is
        # measurable once batch responses get large.
        default_response_class=ORJSONResponse,
    )

    app.add_middleware(GZipMiddleware, minimum_size=settings.gzip_minimum_size)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Attach a correlation id and expose server-side timing on every response."""
        request_id = request.headers.get("x-request-id") or str(uuid4())
        request.state.request_id = request_id

        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        return response

    app.include_router(router)
    app.add_exception_handler(TranslationGatewayError, translation_error_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
    return app


app = create_app()
