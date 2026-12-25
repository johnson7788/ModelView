from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import router as api_router
from backend.core.config import Settings
from backend.core.errors import ApiError, error_body
from backend.core.logging import configure_logging
from backend.repository import ModelRepository
from backend.service import ModelService


logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.ensure_directories()
    configure_logging(settings.log_level)

    repository = ModelRepository(settings.data_dir)
    repository.initialize()
    service = ModelService(settings, repository)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # A process shutdown can orphan jobs still marked "parsing". Do this
        # only when the server actually starts, not when the module is imported.
        recovered = service.recover_interrupted_parses()
        if recovered:
            logger.warning("recovered_interrupted_parses count=%s", recovered)
        yield

    app = FastAPI(
        title="ModelView Studio API",
        description="AI 模型结构可视化与交互分析平台",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.repository = repository
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_origin_regex=settings.allowed_origin_regex,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "request rid=%s method=%s path=%s status=%s duration_ms=%.1f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        body = error_body(exc.code, exc.message)
        body["request_id"] = getattr(request.state, "request_id", None)
        return JSONResponse(status_code=exc.status_code, content=body)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        body = error_body("INVALID_REQUEST", "请求参数不合法，请检查后重试。")
        body["request_id"] = getattr(request.state, "request_id", None)
        return JSONResponse(status_code=422, content=body)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unexpected_error rid=%s path=%s",
            getattr(request.state, "request_id", None),
            request.url.path,
        )
        body = error_body("INTERNAL_ERROR", "服务端发生意外错误，请稍后重试。")
        body["request_id"] = getattr(request.state, "request_id", None)
        return JSONResponse(status_code=500, content=body)

    app.include_router(api_router, prefix="/api")
    return app


app = create_app()
