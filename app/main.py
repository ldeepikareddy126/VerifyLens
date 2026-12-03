"""FastAPI application factory with lifespan, middleware, and routers."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import ORJSONResponse

from app.api.error_handlers import register_exception_handlers
from app.api.router_batch import router as batch_router
from app.api.router_extract import router as extract_router
from app.api.router_health import router as health_router
from app.api.router_quality import router as quality_router
from app.api.router_schema import router as schema_router
from app.core.lifespan import lifespan
from app.core.middleware import ConcurrencyLimitMiddleware, RateLimitMiddleware, RequestContextMiddleware
from app.core.multipart import install_memory_only_multipart_parser
from app.core.settings import settings

install_memory_only_multipart_parser()


def create_app() -> FastAPI:
    """Create and configure the VerifyLens FastAPI application."""
    is_prod = settings.ENVIRONMENT.lower() == "production"

    app = FastAPI(
        title="VerifyLens",
        description="ID Document Field Extraction and Validation Pipeline",
        version=settings.APP_VERSION,
        default_response_class=ORJSONResponse,
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    # Restrictive CORS (no wildcard origins, NFR-SEC-08)
    if settings.CORS_ORIGINS:
        origins = [o for o in settings.CORS_ORIGINS if o != "*"]
        if origins:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=origins,
                allow_credentials=False,
                allow_methods=["GET", "POST", "DELETE"],
                allow_headers=["Authorization", "X-API-Key", "X-Request-ID", "Idempotency-Key"],
            )

    # Middleware order: outer RequestContext wraps ConcurrencyLimit
    app.add_middleware(
        ConcurrencyLimitMiddleware,
        max_concurrent=settings.MAX_CONCURRENT_REQUESTS,
    )
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_minute=settings.RATE_LIMIT_PER_MINUTE,
        redis_required=is_prod,
    )
    app.add_middleware(RequestContextMiddleware)

    register_exception_handlers(app)

    app.include_router(extract_router)
    app.include_router(quality_router)
    app.include_router(batch_router)
    app.include_router(schema_router)
    app.include_router(health_router)

    return app


app = create_app()
