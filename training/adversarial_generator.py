"""Adversarial record generator for invalid-ingestion evaluation (Section 10.1, TST-06)."""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

from training.data_generator import generate_identity


def generate_adversarial_records(count: int = 1000, seed: int = 42) -> list[dict[str, Any]]:
    """Generate invalid-by-construction records across all mutation classes."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    mutation_classes = [
        "transposed_aadhaar",
        "wrong_pan_type",
        "inverted_dates",
        "future_issue_date",
        "underage_dl",
        "bad_mrz_check_digit",
    ]

    for i in range(count):
        m_cls = mutation_classes[i % len(mutation_classes)]
        ident = generate_identity(seed + i)

        if m_cls == "transposed_aadhaar":
            num = list(ident["aadhaar"])
            # Swap two adjacent different digits
            for idx in range(len(num) - 1):
                if num[idx] != num[idx + 1]:
                    num[idx], num[idx + 1] = num[idx + 1], num[idx]
                    break
            records.append(
                {
                    "mutation": m_cls,
                    "document_type": "AADHAAR",
                    "fields": {
                        "document_number": {
                            "value": "".join(num),
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "full_name": {
                            "value": ident["full_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "date_of_birth": {
                            "value": ident["date_of_birth"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "gender": {
                            "value": ident["gender"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                    },
                }
            )
        elif m_cls == "wrong_pan_type":
            pan = list(ident["pan"])
            pan[3] = "Z"  # Invalid 4th char holder type
            records.append(
                {
                    "mutation": m_cls,
                    "document_type": "PAN",
                    "fields": {
                        "document_number": {
                            "value": "".join(pan),
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "full_name": {
                            "value": ident["full_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "father_or_spouse_name": {
                            "value": ident["father_or_spouse_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "date_of_birth": {
                            "value": ident["date_of_birth"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                    },
                }
            )
        elif m_cls == "inverted_dates":
            records.append(
                {
                    "mutation": m_cls,
                    "document_type": "DRIVING_LICENSE",
                    "fields": {
                        "document_number": {
                            "value": ident["driving_license"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "full_name": {
                            "value": ident["full_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "father_or_spouse_name": {
                            "value": ident["father_or_spouse_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "date_of_birth": {
                            "value": ident["date_of_birth"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "issue_date": {
                            "value": ident["expiry_date"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "expiry_date": {
                            "value": ident["issue_date"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "address_full": {
                            "value": ident["address_full"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "pincode": {
                            "value": ident["pincode"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                    },
                }
            )
        elif m_cls == "future_issue_date":
            future = (date.today() + timedelta(days=rng.randint(30, 365))).strftime("%Y-%m-%d")
            records.append(
                {
                    "mutation": m_cls,
                    "document_type": "DRIVING_LICENSE",
                    "fields": {
                        "document_number": {
                            "value": ident["driving_license"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "full_name": {
                            "value": ident["full_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "father_or_spouse_name": {
                            "value": ident["father_or_spouse_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "date_of_birth": {
                            "value": ident["date_of_birth"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "issue_date": {
                            "value": future,
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "expiry_date": {
                            "value": ident["expiry_date"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "address_full": {
                            "value": ident["address_full"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "pincode": {
                            "value": ident["pincode"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                    },
                }
            )
        elif m_cls == "underage_dl":
            minor_dob = (date.today() - timedelta(days=15 * 365)).strftime("%Y-%m-%d")
            records.append(
                {
                    "mutation": m_cls,
                    "document_type": "DRIVING_LICENSE",
                    "fields": {
                        "document_number": {
                            "value": ident["driving_license"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "full_name": {
                            "value": ident["full_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "father_or_spouse_name": {
                            "value": ident["father_or_spouse_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "date_of_birth": {
                            "value": minor_dob,
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "issue_date": {
                            "value": ident["issue_date"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "expiry_date": {
                            "value": ident["expiry_date"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "address_full": {
                            "value": ident["address_full"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "pincode": {
                            "value": ident["pincode"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                    },
                }
            )
        else:  # bad_mrz_check_digit
            bad_l1 = f"P<IND{ident['full_name'].replace(' ', '<<')}".ljust(44, "<")[:44]
            bad_l2 = f"{ident['passport']}9IND9001010M3001010<<<<<<<<<<<<<<09"[:44]
            records.append(
                {
                    "mutation": m_cls,
                    "document_type": "PASSPORT",
                    "fields": {
                        "document_number": {
                            "value": ident["passport"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "full_name": {
                            "value": ident["full_name"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "date_of_birth": {
                            "value": ident["date_of_birth"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "gender": {
                            "value": ident["gender"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "nationality": {"value": "IND", "confidence": 0.96, "source": "MRZ", "bbox": [0, 0, 10, 10]},
                        "issue_date": {
                            "value": ident["issue_date"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "expiry_date": {
                            "value": ident["expiry_date"],
                            "confidence": 0.96,
                            "source": "ANCHOR_REGEX",
                            "bbox": [0, 0, 10, 10],
                        },
                        "place_of_birth": {
                            "value": ident["place_of_birth"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "issuing_authority": {
                            "value": ident["issuing_authority"],
                            "confidence": 0.96,
                            "source": "NER",
                            "bbox": [0, 0, 10, 10],
                        },
                        "mrz_raw": {
                            "value": f"{bad_l1}\n{bad_l2}",
                            "confidence": 0.96,
                            "source": "MRZ",
                            "bbox": [0, 0, 10, 10],
                        },
                    },
                }
            )
    return records
