"""Synthetic Indian ID document generator with SPECIMEN watermark (Section 10.1)."""

from __future__ import annotations

import random
import secrets
import unicodedata
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from faker import Faker
from PIL import Image, ImageDraw, ImageFont

from app.validate.checksums import icao_compute_check_digit, verhoeff_compute_digit

_CITIES = [
    ("BENGALURU", "Karnataka", "560001"),
    ("MUMBAI", "Maharashtra", "400001"),
    ("NEW DELHI", "Delhi", "110001"),
    ("CHENNAI", "Tamil Nadu", "600001"),
    ("HYDERABAD", "Telangana", "500001"),
    ("PUNE", "Maharashtra", "411001"),
    ("JAIPUR", "Rajasthan", "302001"),
    ("LUCKNOW", "Uttar Pradesh", "226001"),
]
FONT_DIR = Path(__file__).with_name("fonts")


@lru_cache(maxsize=8)
def _load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / name), size)


def _ascii_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return " ".join("".join(ch for ch in token if ch.isalpha()) for token in normalized.split()).strip().upper()


def generate_identity(seed: int | None = None, as_of: date = date(2026, 1, 1)) -> dict[str, Any]:
    """Generate fictional Indian identity data reproducibly with valid identifier checksums."""
    seed = seed if seed is not None else secrets.randbits(32)
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    first = _ascii_name(fake.first_name()) or "SAMPLE"
    last = _ascii_name(fake.last_name()) or "PERSON"
    father_first = _ascii_name(fake.first_name()) or "FICTIONAL"
    full_name = f"{first} {last}"
    father_name = f"{father_first} {last}"

    dob_days = rng.randint(20 * 365, 55 * 365)
    dob = as_of - timedelta(days=dob_days)
    issue_dt = as_of - timedelta(days=rng.randint(365, 5 * 365))
    expiry_dt = issue_dt + timedelta(days=10 * 365)
    gender = rng.choice(["MALE", "FEMALE"])
    city, state, pin = rng.choice(_CITIES)

    # Valid PAN: 4th char 'P', 5th char surname initial
    pan_prefix = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3))
    pan_digits = f"{rng.randint(1000, 9999)}"
    pan_last = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    pan = f"{pan_prefix}P{last[0]}{pan_digits}{pan_last}"

    # Valid Aadhaar (Verhoeff)
    aadhaar_11 = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    aadhaar = aadhaar_11 + verhoeff_compute_digit(aadhaar_11)

    # Valid Passport
    pp_letter = rng.choice("ABCDEFGHJKLMNPQRSTUVWXY")
    pp_num = f"{pp_letter}{rng.randint(1, 9)}{rng.randint(10000, 99999)}{rng.randint(1, 9)}"

    # Valid DL
    dl_num = f"KA01{issue_dt.year}{rng.randint(1000000, 9999999)}"

    # Valid Voter ID
    voter_num = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3)) + f"{rng.randint(1000000, 9999999)}"

    return {
        "full_name": full_name,
        "father_or_spouse_name": father_name,
        "date_of_birth": dob.strftime("%Y-%m-%d"),
        "dob_dmy": dob.strftime("%d/%m/%Y"),
        "issue_date": issue_dt.strftime("%Y-%m-%d"),
        "issue_dmy": issue_dt.strftime("%d/%m/%Y"),
        "expiry_date": expiry_dt.strftime("%Y-%m-%d"),
        "expiry_dmy": expiry_dt.strftime("%d/%m/%Y"),
        "gender": gender,
        "address_full": f"12 MG ROAD, {city}, {state} {pin}",
        "pincode": pin,
        "state_or_region": state,
        "city": city,
        "nationality": "IND",
        "place_of_birth": city,
        "issuing_authority": f"SAMPLE OFFICE {city}",
        "pan": pan,
        "aadhaar": aadhaar,
        "passport": pp_num,
        "driving_license": dl_num,
        "voter_id": voter_num,
    }


def _build_mrz_td3(identity: dict[str, Any]) -> str:
    parts = identity["full_name"].split()
    surname = parts[-1]
    given = " ".join(parts[:-1])
    l1_name = f"{surname}<<{given.replace(' ', '<')}"
    l1 = f"P<IND{l1_name}".ljust(44, "<")[:44]

    doc_raw = identity["passport"].ljust(9, "<")[:9]
    doc_cd = icao_compute_check_digit(doc_raw)
    dob_dt = date.fromisoformat(identity["date_of_birth"])
    dob_raw = dob_dt.strftime("%y%m%d")
    dob_cd = icao_compute_check_digit(dob_raw)
    sex = "M" if identity["gender"] == "MALE" else "F"
    exp_dt = date.fromisoformat(identity["expiry_date"])
    exp_raw = exp_dt.strftime("%y%m%d")
    exp_cd = icao_compute_check_digit(exp_raw)
    pers_raw = "<" * 14
    pers_cd = icao_compute_check_digit(pers_raw)
    comp_cd = icao_compute_check_digit(doc_raw + doc_cd + dob_raw + dob_cd + exp_raw + exp_cd + pers_raw + pers_cd)
    l2 = f"{doc_raw}{doc_cd}IND{dob_raw}{dob_cd}{sex}{exp_raw}{exp_cd}{pers_raw}{pers_cd}{comp_cd}"
    return f"{l1}\n{l2}"


def render_synthetic_document(
    doc_type: str,
    identity: dict[str, Any] | None = None,
    seed: int | None = None,
    template_id: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render a generic, visibly marked specimen with field-level ground-truth boxes."""
    if doc_type not in {"PAN", "AADHAAR", "PASSPORT", "DRIVING_LICENSE", "VOTER_ID"}:
        raise ValueError(f"Unsupported synthetic document type: {doc_type}")
    if not 0 <= template_id < 6:
        raise ValueError("template_id must be in the range 0..5")

    seed = seed if seed is not None else secrets.randbits(32)
    ident = identity or generate_identity(seed)
    draw_fields: list[tuple[str, str, str]] = []
    gt: dict[str, Any] = {
        "document_type": doc_type,
        "specimen": True,
        "template_id": f"{doc_type}-T{template_id:02d}",
    }

    if doc_type == "PAN":
        draw_fields = [
            ("document_number", "PAN number", ident["pan"]),
            ("full_name", "Name", ident["full_name"]),
            ("father_or_spouse_name", "Parent name", ident["father_or_spouse_name"]),
            ("date_of_birth", "Date of birth", ident["dob_dmy"]),
        ]
        gt.update(
            {
                "document_number": ident["pan"],
                "full_name": ident["full_name"],
                "father_or_spouse_name": ident["father_or_spouse_name"],
                "date_of_birth": ident["date_of_birth"],
            }
        )
    elif doc_type == "AADHAAR":
        num = ident["aadhaar"]
        spaced = f"{num[:4]} {num[4:8]} {num[8:]}"
        draw_fields = [
            ("full_name", "नाम / Name", ident["full_name"]),
            ("date_of_birth", "जन्म तिथि / Date of birth", ident["dob_dmy"]),
            ("gender", "लिंग / Gender", ident["gender"]),
            ("document_number", "Specimen number", spaced),
        ]
        gt.update(
            {
                "document_number": num,
                "full_name": ident["full_name"],
                "date_of_birth": ident["date_of_birth"],
                "gender": ident["gender"],
            }
        )
    elif doc_type == "PASSPORT":
        mrz = _build_mrz_td3(ident)
        draw_fields = [
            ("document_number", "Passport number", ident["passport"]),
            ("full_name", "Name", ident["full_name"]),
            ("nationality", "Nationality code", "IND"),
            ("date_of_birth", "Date of birth", ident["dob_dmy"]),
            ("gender", "Gender", ident["gender"]),
            ("place_of_birth", "Place of birth", ident["place_of_birth"]),
            ("issuing_authority", "Issuing authority", ident["issuing_authority"]),
            ("issue_date", "Issue date", ident["issue_dmy"]),
            ("expiry_date", "Expiry date", ident["expiry_dmy"]),
            ("mrz_raw", "Machine-readable zone", mrz),
        ]
        gt.update(
            {
                "document_number": ident["passport"],
                "full_name": ident["full_name"],
                "nationality": "IND",
                "date_of_birth": ident["date_of_birth"],
                "gender": ident["gender"],
                "place_of_birth": ident["place_of_birth"],
                "issuing_authority": ident["issuing_authority"],
                "issue_date": ident["issue_date"],
                "expiry_date": ident["expiry_date"],
                "mrz_raw": mrz,
            }
        )
    elif doc_type == "DRIVING_LICENSE":
        draw_fields = [
            ("document_number", "Licence number", ident["driving_license"]),
            ("full_name", "Name", ident["full_name"]),
            ("father_or_spouse_name", "Parent name", ident["father_or_spouse_name"]),
            ("date_of_birth", "Date of birth", ident["dob_dmy"]),
            ("issue_date", "Issue date", ident["issue_dmy"]),
            ("expiry_date", "Expiry date", ident["expiry_dmy"]),
            ("address_full", "Address", ident["address_full"]),
            ("pincode", "Postal code", ident["pincode"]),
            ("state_or_region", "Region", ident["state_or_region"]),
        ]
        gt.update(
            {
                "document_number": ident["driving_license"],
                "full_name": ident["full_name"],
                "father_or_spouse_name": ident["father_or_spouse_name"],
                "date_of_birth": ident["date_of_birth"],
                "issue_date": ident["issue_date"],
                "expiry_date": ident["expiry_date"],
                "address_full": ident["address_full"],
                "pincode": ident["pincode"],
                "state_or_region": ident["state_or_region"],
            }
        )
    else:
        draw_fields = [
            ("document_number", "Specimen voter ID", ident["voter_id"]),
            ("full_name", "नाम / Name", ident["full_name"]),
            ("father_or_spouse_name", "अभिभावक / Parent name", ident["father_or_spouse_name"]),
            ("gender", "लिंग / Gender", ident["gender"]),
            ("date_of_birth", "जन्म तिथि / Date of birth", ident["dob_dmy"]),
            ("address_full", "पता / Address", ident["address_full"]),
            ("pincode", "Postal code", ident["pincode"]),
        ]
        gt.update(
            {
                "document_number": ident["voter_id"],
                "full_name": ident["full_name"],
                "father_or_spouse_name": ident["father_or_spouse_name"],
                "gender": ident["gender"],
                "date_of_birth": ident["date_of_birth"],
                "address_full": ident["address_full"],
                "pincode": ident["pincode"],
            }
        )

    template_variant = template_id
    labels = {
        "document_number": (
            "Document number",
            "Specimen number",
            "ID number",
            "Card number",
            "Document no.",
            "Identity number",
        ),
        "full_name": ("Name", "Full name", "Holder name", "Name of holder", "Applicant name", "Person name"),
        "father_or_spouse_name": (
            "Parent name",
            "Father or spouse",
            "Guardian name",
            "Father's name",
            "Parent/guardian",
            "Family name",
        ),
        "date_of_birth": ("Date of birth", "DOB", "Birth date", "Birth", "Born on", "Date born"),
        "gender": ("Gender", "Sex", "Gender", "Sex", "Gender", "Sex"),
        "issue_date": ("Issue date", "Date issued", "Issued on", "Date of issue", "Issue", "Issued"),
        "expiry_date": ("Expiry date", "Valid until", "Expires on", "Date of expiry", "Expiry", "Valid to"),
        "address_full": ("Address", "Full address", "Residence", "Address details", "Home address", "Location"),
        "pincode": ("Postal code", "PIN code", "Postcode", "PIN", "Postal", "ZIP/PIN"),
        "state_or_region": ("State or region", "State", "Region", "State/region", "Province", "State name"),
        "nationality": ("Nationality", "Country code", "Nationality code", "Country", "Citizenship", "Nation"),
        "place_of_birth": ("Place of birth", "Birthplace", "Born at", "Birth place", "Birth location", "POB"),
        "issuing_authority": (
            "Issuing authority",
            "Issued by",
            "Authority",
            "Issuing office",
            "Office",
            "Issued at",
        ),
        "mrz_raw": ("Machine-readable zone", "MRZ", "Machine code", "Travel document code", "MRZ lines", "Code"),
    }
    localized_labels = {
        "AADHAAR": {
            "date_of_birth": (
                "जन्म तिथि / Date of birth",
                "जन्म / DOB",
                "जन्म / Birth",
                "जन्म दिनांक / Date born",
                "जन्म तारीख / Born on",
                "जन्म / Birth date",
            ),
            "gender": ("लिंग / Gender", "लिंग / Sex", "लिंग", "लिंग विवरण / Gender", "लिंग / Sex", "लिंग"),
            "full_name": (
                "नाम / Name",
                "पूरा नाम / Full name",
                "धारक / Holder name",
                "नाम / Person name",
                "पहचान नाम / Name",
                "नाम / Applicant name",
            ),
        },
        "VOTER_ID": {
            "date_of_birth": (
                "जन्म तिथि / Date of birth",
                "जन्म / DOB",
                "जन्म / Birth",
                "जन्म दिनांक / Date born",
                "जन्म तारीख / Born on",
                "जन्म / Birth date",
            ),
            "gender": ("लिंग / Gender", "लिंग / Sex", "लिंग", "लिंग विवरण / Gender", "लिंग / Sex", "लिंग"),
            "full_name": (
                "नाम / Name",
                "पूरा नाम / Full name",
                "धारक / Holder name",
                "नाम / Person name",
                "पहचान नाम / Name",
                "नाम / Applicant name",
            ),
            "father_or_spouse_name": (
                "अभिभावक / Parent",
                "पिता / Father",
                "अभिभावक / Guardian",
                "पिता या पति / Father or spouse",
                "परिवार / Family",
                "अभिभावक का नाम / Guardian name",
            ),
            "address_full": (
                "पता / Address",
                "निवास / Residence",
                "पूरा पता / Full address",
                "घर का पता / Home address",
                "पता विवरण / Address details",
                "स्थान / Location",
            ),
        },
    }
    localized = localized_labels.get(doc_type, {})
    draw_fields = [
        (
            field_name,
            localized[field_name][template_variant % len(localized[field_name])]
            if field_name in localized
            else labels[field_name][template_variant % len(labels[field_name])],
            value,
        )
        for field_name, _label, value in draw_fields
    ]

    image = Image.new("RGB", (960, 600), (246 - (template_id % 3) * 4, 246, 239 + (template_id % 2) * 5))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((24, 24, 936, 576), radius=18, outline=(58, 68, 78), width=3)
    draw.rectangle((28, 28, 932, 100), fill=(222, 230, 235))
    latin_font = _load_font("NotoSansDevanagari.ttf", 24)
    label_font = _load_font("NotoSansDevanagari.ttf", 18)
    value_font = _load_font("NotoSansDevanagari.ttf", 22)
    mrz_font = _load_font("OCR-B.ttf", 21)
    draw.text((50, 42), f"SYNTHETIC SPECIMEN - {doc_type.replace('_', ' ')}", font=latin_font, fill=(35, 45, 54))
    draw.text((54, 105), "NOT A REAL IDENTITY DOCUMENT", font=label_font, fill=(94, 103, 111))

    boxes: dict[str, list[int]] = {}
    rows = len(draw_fields)
    top, bottom = 154, 535
    if template_id % 3 == 0:
        positions = [(50, top + i * min(55, (bottom - top) // rows)) for i in range(rows)]
        label_on_top = False
    elif template_id % 3 == 1:
        if doc_type == "PASSPORT":
            positions = [(50 + (i % 2) * 445, top + (i // 2) * 65) for i in range(rows - 1)]
            positions.append((50, bottom - 60))
        else:
            row_height = 78
            positions = [(50 + (i % 2) * 445, top + (i // 2) * row_height) for i in range(rows)]
        label_on_top = True
    else:
        positions = [(50, top + i * min(55, (bottom - top) // rows)) for i in range(rows)]
        label_on_top = True

    for (field_name, label, value), (x, y) in zip(draw_fields, positions, strict=True):
        chosen_font = mrz_font if field_name == "mrz_raw" else value_font
        if label_on_top:
            draw.text((x, y), label, font=label_font, fill=(80, 90, 100))
            value_y = y + 22
        else:
            draw.text((x, y), f"{label}:", font=label_font, fill=(80, 90, 100))
            value_y = y + 23
        value_lines = value.splitlines() or [value]
        gt.setdefault("field_labels", {})[field_name] = label
        gt.setdefault("ocr_ground_truth_lines", []).append(f"{label}:" if not label_on_top else label)
        gt["ocr_ground_truth_lines"].extend(value_lines)
        for line_index, value_line in enumerate(value_lines):
            line_y = value_y + line_index * 24
            draw.text((x, line_y), value_line, font=chosen_font, fill=(20, 28, 35))
        value_box = draw.textbbox((x, value_y), value_lines[0], font=chosen_font)
        boxes[field_name] = [
            int(value_box[0]),
            int(value_box[1]),
            int(value_box[2]),
            int(value_box[3]) + (len(value_lines) - 1) * 24,
        ]

    watermark = Image.new("RGBA", image.size, (255, 255, 255, 0))
    watermark_draw = ImageDraw.Draw(watermark)
    watermark_font = _load_font("NotoSansDevanagari.ttf", 86)
    watermark_draw.text((165, 246), "SPECIMEN", font=watermark_font, fill=(155, 35, 35, 105), stroke_width=2)
    watermark = watermark.rotate(24, resample=Image.Resampling.BICUBIC)
    image = Image.alpha_composite(image.convert("RGBA"), watermark).convert("RGB")

    gt["bounding_boxes"] = boxes
    gt["ocr_ground_truth_text"] = "\n".join(
        [
            f"SYNTHETIC SPECIMEN - {doc_type.replace('_', ' ')}",
            "NOT A REAL IDENTITY DOCUMENT",
            *gt.pop("ocr_ground_truth_lines"),
            "SPECIMEN",
        ]
    )
    image_array = np.asarray(image)
    return image_array[:, :, ::-1].copy(), gt
