"""Day-first date parsing with DAY and YEAR precision (FR-ENT-11, DAT-04)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class DateParseResult:
    """Parsed ISO 8601 date and its precision."""

    iso_date: str
    precision: str  # "DAY" or "YEAR"


_YEAR_ONLY_RE = re.compile(r"^(?:19|20)\d{2}$")
_DATE_FORMATS: tuple[str, ...] = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%Y-%m-%d",
)


def parse_date(text: str) -> DateParseResult | None:
    """Parse dates in DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY, DD MMM YYYY, and year-only forms."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return None

    if _YEAR_ONLY_RE.match(cleaned):
        return DateParseResult(iso_date=cleaned, precision="YEAR")

    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt)
            return DateParseResult(iso_date=dt.strftime("%Y-%m-%d"), precision="DAY")
        except ValueError:
            continue

    return None
