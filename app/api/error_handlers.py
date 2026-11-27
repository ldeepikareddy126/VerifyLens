"""Global exception handlers mapping errors to HTTP status codes (Section 8.3, FR-API-09)."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import ORJSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.errors import ErrorCode, VerifyLensError
from app.core.logging import get_logger, log_event, request_id_var
from app.core.metrics import REQUESTS_TOTAL

logger = get_logger("errors")


def register_exception_handlers(app: FastAPI) -> None:
    """Register VerifyLens, validation, and fallback 500 exception handlers."""

    @app.exception_handler(VerifyLensError)
    async def verifylens_error_handler(request: Request, exc: VerifyLensError) -> ORJSONResponse:
        req_id = getattr(request.state, "request_id", request_id_var.get(""))
        REQUESTS_TOTAL.labels(
            endpoint=request.url.path,
            status=str(exc.status_code),
            error_code=exc.code.value,
        ).inc()
        log_event(
            logger,
            30,
            "verifylens_error",
            endpoint=request.url.path,
            http_status=exc.status_code,
            error_code=exc.code.value,
        )
        body: dict[str, object] = {
            "request_id": req_id,
            "code": exc.code.value,
            "message": exc.message,
        }
        if exc.details is not None:
            body["details"] = exc.details
        return ORJSONResponse(
            status_code=exc.status_code,
            content=body,
            headers={**exc.headers, "X-Request-ID": req_id},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> ORJSONResponse:
        req_id = getattr(request.state, "request_id", request_id_var.get(""))
        _ = exc
        return ORJSONResponse(
            status_code=400,
            headers={"X-Request-ID": req_id},
            content={
                "request_id": req_id,
                "code": ErrorCode.INVALID_FILE.value,
                "message": "Malformed request parameters",
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> ORJSONResponse:
        req_id = getattr(request.state, "request_id", request_id_var.get(""))
        too_large = exc.detail in ("VERIFYLENS_FILE_TOO_LARGE", "VERIFYLENS_BATCH_TOO_LARGE")
        code = (
            ErrorCode.FILE_TOO_LARGE
            if too_large
            else (ErrorCode.NOT_FOUND if exc.status_code == 404 else ErrorCode.INVALID_FILE)
        )
        status_code = 413 if too_large else exc.status_code
        message = "Upload exceeds configured limit" if too_large else "Request could not be processed"
        return ORJSONResponse(
            status_code=status_code,
            headers={"X-Request-ID": req_id},
            content={"request_id": req_id, "code": code.value, "message": message},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> ORJSONResponse:
        req_id = getattr(request.state, "request_id", request_id_var.get(""))
        _ = exc
        REQUESTS_TOTAL.labels(
            endpoint=request.url.path,
            status="500",
            error_code=ErrorCode.INTERNAL_ERROR.value,
        ).inc()
        log_event(
            logger,
            40,
            "unhandled_exception",
            endpoint=request.url.path,
            http_status=500,
            error_code=ErrorCode.INTERNAL_ERROR.value,
        )
        # 500 body holds request_id only (Section 8.3, 9.3)
        return ORJSONResponse(
            status_code=500,
            headers={"X-Request-ID": req_id},
            content={"request_id": req_id},
        )
