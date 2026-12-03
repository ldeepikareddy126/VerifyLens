"""Authentication and scope-based authorization (NFR-SEC-01, FR-VAL-08)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Annotated

import jwt
from fastapi import Depends, Header
from jwt.exceptions import InvalidTokenError

from app.core.errors import ErrorCode, VerifyLensError
from app.core.settings import settings

SCOPE_EXTRACT = "extract:read"
SCOPE_AADHAAR_UNMASK = "aadhaar:unmask"


def _api_key_subject(api_key: str, role: str) -> str:
    """Derive a stable non-secret caller ID for ownership-scoped resources."""
    fingerprint = hashlib.sha256(api_key.encode()).hexdigest()[:16]
    return f"api-key-{role}:{fingerprint}"


@dataclass(frozen=True)
class AuthContext:
    """Authenticated caller identity and granted scopes."""

    subject: str
    scopes: frozenset[str]

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes


def require_extract_scope(auth: AuthContext) -> None:
    """Reject authenticated callers that lack access to document extraction."""
    if not auth.has_scope(SCOPE_EXTRACT):
        raise VerifyLensError(
            ErrorCode.FORBIDDEN,
            "The extract:read scope is required",
            status_code=403,
        )


async def get_auth_context(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> AuthContext:
    """Authenticate caller via X-API-Key or Authorization: Bearer <jwt>.

    If neither API_KEYS nor JWT_SECRET is configured (e.g., local dev/tests),
    allows anonymous access with standard extract scope (without aadhaar:unmask).
    """
    auth_configured = bool(settings.API_KEYS or settings.ADMIN_API_KEYS or settings.JWT_SECRET)

    if x_api_key:
        if x_api_key in settings.ADMIN_API_KEYS:
            return AuthContext(
                subject=_api_key_subject(x_api_key, "admin"),
                scopes=frozenset({SCOPE_EXTRACT, SCOPE_AADHAAR_UNMASK}),
            )
        if x_api_key in settings.API_KEYS:
            return AuthContext(
                subject=_api_key_subject(x_api_key, "client"),
                scopes=frozenset({SCOPE_EXTRACT}),
            )
        if auth_configured:
            raise VerifyLensError(
                ErrorCode.UNAUTHORIZED,
                "Invalid API key",
                status_code=401,
            )

    if authorization:
        parts = authorization.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise VerifyLensError(
                ErrorCode.UNAUTHORIZED,
                "Invalid Authorization header format",
                status_code=401,
            )
        token = parts[1].strip()
        if not settings.JWT_SECRET:
            raise VerifyLensError(
                ErrorCode.UNAUTHORIZED,
                "JWT authentication not configured",
                status_code=401,
            )
        try:
            decode_kwargs: dict[str, object] = {
                "algorithms": [settings.JWT_ALGORITHM],
            }
            if settings.JWT_ISSUER:
                decode_kwargs["issuer"] = settings.JWT_ISSUER
            if settings.JWT_AUDIENCE:
                decode_kwargs["audience"] = settings.JWT_AUDIENCE
            if settings.JWT_REQUIRE_EXP or settings.ENVIRONMENT.lower() == "production":
                decode_kwargs["options"] = {"require": ["exp"]}

            payload = jwt.decode(
                token,
                settings.JWT_SECRET,
                **decode_kwargs,  # type: ignore[arg-type]
            )
            has_scope_claim = "scopes" in payload or "scope" in payload
            raw_scopes = payload.get("scopes", payload.get("scope", ""))
            if isinstance(raw_scopes, str):
                scopes = frozenset(s for s in raw_scopes.split() if s)
            elif isinstance(raw_scopes, list):
                scopes = frozenset(str(s) for s in raw_scopes)
            else:
                scopes = frozenset()
            return AuthContext(
                subject=str(payload.get("sub", "jwt-client")),
                scopes=scopes if has_scope_claim else frozenset({SCOPE_EXTRACT}),
            )
        except InvalidTokenError as exc:
            raise VerifyLensError(
                ErrorCode.UNAUTHORIZED,
                "Invalid or expired bearer token",
                status_code=401,
            ) from exc

    if auth_configured:
        raise VerifyLensError(
            ErrorCode.UNAUTHORIZED,
            "Missing authentication credentials",
            status_code=401,
        )

    return AuthContext(subject="anonymous-dev", scopes=frozenset({SCOPE_EXTRACT}))


AuthDep = Annotated[AuthContext, Depends(get_auth_context)]
