"""Error code catalogue and structured VerifyLens exceptions (Appendix A, FR-API-09)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    """Stable error and flag codes from SRS Appendix A."""

    # Request / Service errors
    INVALID_FILE = "INVALID_FILE"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    UNSUPPORTED_MEDIA_TYPE = "UNSUPPORTED_MEDIA_TYPE"
    QUALITY_REJECTED = "QUALITY_REJECTED"
    UNSUPPORTED_DOCUMENT = "UNSUPPORTED_DOCUMENT"
    NO_TEXT_DETECTED = "NO_TEXT_DETECTED"
    TOO_MANY_REQUESTS = "TOO_MANY_REQUESTS"
    REQUEST_TIMEOUT = "REQUEST_TIMEOUT"
    UNAUTHORIZED = "UNAUTHORIZED"
    FORBIDDEN = "FORBIDDEN"
    NOT_FOUND = "NOT_FOUND"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"

    # Quality warnings
    LOW_SHARPNESS = "LOW_SHARPNESS"
    GLARE = "GLARE"
    LOW_CONTRAST = "LOW_CONTRAST"
    SMALL_DOCUMENT = "SMALL_DOCUMENT"

    # HARD validation errors
    MISSING_MANDATORY_FIELD = "MISSING_MANDATORY_FIELD"
    INVALID_FORMAT = "INVALID_FORMAT"
    INVALID_CHECKSUM = "INVALID_CHECKSUM"
    DATE_LOGIC_CONFLICT = "DATE_LOGIC_CONFLICT"
    UNDERAGE = "UNDERAGE"

    # SOFT validation errors
    PAN_SURNAME_MISMATCH = "PAN_SURNAME_MISMATCH"
    PIN_STATE_MISMATCH = "PIN_STATE_MISMATCH"
    MRZ_VIZ_MISMATCH = "MRZ_VIZ_MISMATCH"
    VALIDITY_PERIOD_UNUSUAL = "VALIDITY_PERIOD_UNUSUAL"
    AMBIGUOUS_CORRECTION = "AMBIGUOUS_CORRECTION"

    # Field flags
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    OCR_CORRECTED = "OCR_CORRECTED"


class VerifyLensError(Exception):
    """Base exception for all VerifyLens domain and HTTP errors."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details
        self.headers = headers or {}


class InvalidFileError(VerifyLensError):
    def __init__(self, message: str = "File is corrupt, truncated or unreadable") -> None:
        super().__init__(ErrorCode.INVALID_FILE, message, status_code=400)


class FileTooLargeError(VerifyLensError):
    def __init__(self, message: str = "Upload exceeds maximum allowed size") -> None:
        super().__init__(ErrorCode.FILE_TOO_LARGE, message, status_code=413)


class UnsupportedMediaTypeError(VerifyLensError):
    def __init__(self, message: str = "Unsupported file type") -> None:
        super().__init__(ErrorCode.UNSUPPORTED_MEDIA_TYPE, message, status_code=415)


class QualityRejectedError(VerifyLensError):
    def __init__(
        self,
        message: str = "Image quality below minimum threshold",
        retake_hints: list[str] | None = None,
    ) -> None:
        details = {"retake_hints": retake_hints or []}
        super().__init__(ErrorCode.QUALITY_REJECTED, message, status_code=422, details=details)


class UnsupportedDocumentError(VerifyLensError):
    def __init__(self, message: str = "Document type not recognized with enough confidence") -> None:
        super().__init__(ErrorCode.UNSUPPORTED_DOCUMENT, message, status_code=422)


class NoTextDetectedError(VerifyLensError):
    def __init__(self, message: str = "OCR found no text in the document") -> None:
        super().__init__(ErrorCode.NO_TEXT_DETECTED, message, status_code=422)


class TooManyRequestsError(VerifyLensError):
    def __init__(self, retry_after: int = 1) -> None:
        super().__init__(
            ErrorCode.TOO_MANY_REQUESTS,
            "Concurrency limit reached",
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )


class RequestTimeoutError(VerifyLensError):
    def __init__(self, message: str = "Hard per-request timeout exceeded") -> None:
        super().__init__(ErrorCode.REQUEST_TIMEOUT, message, status_code=503)


class ServiceUnavailableError(VerifyLensError):
    def __init__(self, message: str = "Service is not ready") -> None:
        super().__init__(ErrorCode.SERVICE_UNAVAILABLE, message, status_code=503)
