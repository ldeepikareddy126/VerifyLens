"""Privacy test verifying structured logs never emit PII values (TST-09, AC-08, NFR-SEC-03)."""

from __future__ import annotations

import logging
import re
from io import StringIO

from app.core.logging import StructuredAllowlistFormatter, log_event


def test_tst_09_logs_never_contain_pii_patterns() -> None:
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredAllowlistFormatter())
    logger = logging.getLogger("verifylens.test_pii_logs")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)

    log_event(
        logger,
        logging.INFO,
        "extraction_complete",
        request_id="req_abc123",
        document_type="PAN",
        status="VERIFIED",
        error_type="RuntimeError",
        error_errno=2,
        value="ABCPS1234K",
        full_name="ROHAN SHARMA",
        aadhaar="234567890126",
        filename="rohan_pan.jpg",
        ocr_text="INCOME TAX DEPARTMENT ABCPS1234K",
    )
    formatted = stream.getvalue()

    assert "req_abc123" in formatted
    assert '"error_type": "RuntimeError"' in formatted
    assert '"error_errno": 2' in formatted
    assert not re.search(r"[A-Z]{5}[0-9]{4}[A-Z]", formatted)
    assert not re.search(r"\b[2-9][0-9]{11}\b", formatted)
    assert "ROHAN SHARMA" not in formatted
    assert "rohan_pan.jpg" not in formatted
