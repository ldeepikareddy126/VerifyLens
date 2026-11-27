"""Multi-line address assembly and PIN/state splitting (FR-ENT-10)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ocr.interface import OcrLine, OcrToken
from app.rules.loader import RulesConfig

_PIN_RE = re.compile(r"\b([1-9][0-9]{5})\b")
_NOISE_RE = re.compile(r"^(?:VID|AADHAAR|UIDAI|WWW\.|HTTP|HELP@|1947)", re.IGNORECASE)


@dataclass(frozen=True)
class AddressParseResult:
    """Assembled address with extracted PIN code, state, and token provenance."""

    address_full: str
    pincode: str | None
    state_or_region: str | None
    tokens: list[OcrToken]
    bbox: list[int]
    page: int


def parse_address(
    ocr_lines: list[OcrLine],
    start_line_idx: int,
    rules: RulesConfig,
) -> AddressParseResult | None:
    """Assemble multi-line address between anchor and PIN line, removing noise lines."""
    if start_line_idx < 0 or start_line_idx >= len(ocr_lines):
        return None

    collected_lines: list[OcrLine] = []
    found_pin: str | None = None
    start_page = ocr_lines[start_line_idx].page

    for idx in range(start_line_idx, min(len(ocr_lines), start_line_idx + 8)):
        ln = ocr_lines[idx]
        if ln.page != start_page:
            break
        text = ln.text.strip()
        if not text or _NOISE_RE.match(text):
            continue

        # Strip leading "Address:" label on first line
        if idx == start_line_idx:
            text = re.sub(
                r"^(?:Address|Present Address|Permanent Address|पता)\s*[:\-]?\s*", "", text, flags=re.IGNORECASE
            ).strip()

        if text:
            collected_lines.append(ln)

        pin_match = _PIN_RE.search(ln.text)
        if pin_match:
            found_pin = pin_match.group(1)
            break

    if not collected_lines:
        return None

    parts: list[str] = []
    all_tokens: list[OcrToken] = []
    for i, ln in enumerate(collected_lines):
        t = ln.text.strip()
        if i == 0:
            t = re.sub(
                r"^(?:Address|Present Address|Permanent Address|पता)\s*[:\-]?\s*", "", t, flags=re.IGNORECASE
            ).strip()
        if t:
            parts.append(t)
        all_tokens.extend(ln.tokens)

    full_address = re.sub(r"\s+", " ", ", ".join(parts)).strip(" ,")
    if not full_address:
        return None

    # Infer state from address text or PIN prefix lookup
    detected_state: str | None = None
    upper_addr = full_address.upper()
    for state in rules.valid_states:
        if state.upper() in upper_addr:
            detected_state = state
            break
    if detected_state is None:
        for alias, canonical in rules.state_aliases.items():
            if alias in upper_addr:
                detected_state = canonical
                break
    if detected_state is None and found_pin:
        candidates = rules.pin_state_mapping.get(found_pin[:2], [])
        if len(candidates) == 1:
            detected_state = candidates[0]

    bbox = (
        [
            min(t.bbox[0] for t in all_tokens),
            min(t.bbox[1] for t in all_tokens),
            max(t.bbox[2] for t in all_tokens),
            max(t.bbox[3] for t in all_tokens),
        ]
        if all_tokens
        else [0, 0, 0, 0]
    )

    return AddressParseResult(
        address_full=full_address,
        pincode=found_pin,
        state_or_region=detected_state,
        tokens=all_tokens,
        bbox=bbox,
        page=start_page,
    )
