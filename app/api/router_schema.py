"""Schema introspection endpoint generated from Pydantic models (DAT-01)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.core.errors import ErrorCode, VerifyLensError
from app.core.security import AuthDep, require_extract_scope
from app.validate.models import DOCUMENT_MODELS, get_schema_definition

router = APIRouter(prefix="/api/v1", tags=["schema"])


@router.get("/schema/{document_type}")
async def get_document_schema(
    request: Request,
    auth: AuthDep,
    document_type: str,
) -> dict[str, Any]:
    """Return field matrix and validation rules derived from Pydantic models (DAT-01)."""
    require_extract_scope(auth)
    key = document_type.upper()
    if key not in DOCUMENT_MODELS:
        raise VerifyLensError(
            ErrorCode.NOT_FOUND,
            f"Unknown document type: {document_type}",
            status_code=404,
        )
    return get_schema_definition(key, request.app.state.rules)
