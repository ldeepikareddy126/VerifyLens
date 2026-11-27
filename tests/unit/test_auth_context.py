"""Authentication subject isolation for ownership-scoped resources."""

from __future__ import annotations

import asyncio

import pytest
from jose import jwt

from app.core.errors import VerifyLensError
from app.core.security import (
    SCOPE_AADHAAR_UNMASK,
    SCOPE_EXTRACT,
    AuthContext,
    get_auth_context,
    require_extract_scope,
)
from app.core.settings import settings


def test_api_keys_receive_distinct_non_secret_subjects(monkeypatch) -> None:
    monkeypatch.setattr(settings, "API_KEYS", ["client-one-secret", "client-two-secret"])
    monkeypatch.setattr(settings, "ADMIN_API_KEYS", [])
    monkeypatch.setattr(settings, "JWT_SECRET", "")

    first = asyncio.run(get_auth_context(x_api_key="client-one-secret"))
    second = asyncio.run(get_auth_context(x_api_key="client-two-secret"))

    assert first.subject != second.subject
    assert "client-one-secret" not in first.subject
    assert "client-two-secret" not in second.subject


def test_unmask_scope_does_not_grant_extraction_access() -> None:
    auth = AuthContext(subject="jwt-client", scopes=frozenset({SCOPE_AADHAAR_UNMASK}))
    with pytest.raises(VerifyLensError) as error:
        require_extract_scope(auth)
    assert error.value.status_code == 403

    require_extract_scope(AuthContext(subject="client", scopes=frozenset({SCOPE_EXTRACT})))


def test_explicit_empty_jwt_scopes_do_not_grant_extraction(monkeypatch) -> None:
    monkeypatch.setattr(settings, "API_KEYS", [])
    monkeypatch.setattr(settings, "ADMIN_API_KEYS", [])
    monkeypatch.setattr(settings, "JWT_SECRET", "test-secret")
    token = jwt.encode({"sub": "client", "scopes": []}, "test-secret", algorithm="HS256")

    auth = asyncio.run(get_auth_context(authorization=f"Bearer {token}"))
    with pytest.raises(VerifyLensError) as error:
        require_extract_scope(auth)
    assert error.value.status_code == 403
