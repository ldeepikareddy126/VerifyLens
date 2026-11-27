"""Evaluation metrics matching SRS Section 10.5 definitions."""

from __future__ import annotations

import random

import numpy as np
from rapidfuzz.distance import Levenshtein

from app.entities.date_parser import parse_date

_DATE_FIELDS = frozenset({"date_of_birth", "issue_date", "expiry_date"})
_IDENTIFIER_FIELDS = frozenset({"document_number", "pincode"})
_FUZZY_TEXT_FIELDS = frozenset({"full_name", "father_or_spouse_name", "address_full"})


def compute_cer(predicted: str, ground_truth: str) -> float:
    """Compute Character Error Rate: (S + D + I) / N."""
    if not ground_truth:
        raise ValueError("ground_truth must contain at least one character")
    dist = Levenshtein.distance(predicted, ground_truth)
    return dist / float(len(ground_truth))


def compute_wer(predicted: str, ground_truth: str) -> float:
    """Compute Word Error Rate: (S + D + I) / N over whitespace-split words."""
    gt_words = ground_truth.split()
    pred_words = predicted.split()
    if not gt_words:
        raise ValueError("ground_truth must contain at least one word")
    # Dynamic programming edit distance over word sequences
    n, m = len(pred_words), len(gt_words)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if pred_words[i - 1] == gt_words[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m] / float(len(gt_words))


def is_field_correct(
    predicted: str | None,
    ground_truth: str | None,
    field_name: str,
    allow_fuzzy_text: bool = False,
) -> bool:
    """Determine field correctness per Section 10.5."""
    if predicted is None or ground_truth is None:
        return predicted is None and ground_truth is None
    p = " ".join(predicted.strip().upper().split())
    g = " ".join(ground_truth.strip().upper().split())
    if p == g:
        return True
    if field_name in _DATE_FIELDS:
        parsed_p = parse_date(p)
        parsed_g = parse_date(g)
        return parsed_p is not None and parsed_g is not None and parsed_p.iso_date == parsed_g.iso_date
    if field_name in _IDENTIFIER_FIELDS:
        return "".join(p.split()).replace("-", "") == "".join(g.split()).replace("-", "")
    if allow_fuzzy_text and field_name in _FUZZY_TEXT_FIELDS:
        sim = Levenshtein.normalized_similarity(p, g)
        return sim >= 0.90
    return False


def compute_field_f1(
    predictions: list[dict[str, str | None]],
    ground_truths: list[dict[str, str | None]],
    field_name: str | None = None,
) -> dict[str, float]:
    """Compute micro-F1 (all fields or a single field) per Section 10.5."""
    if not predictions:
        raise ValueError("At least one document is required to compute field F1")
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must contain the same number of documents")
    tp = fp = fn = 0
    for pred_doc, gt_doc in zip(predictions, ground_truths, strict=True):
        keys = [field_name] if field_name else sorted(set(pred_doc.keys()) | set(gt_doc.keys()))
        for k in keys:
            if k == "document_type":
                continue
            pv = pred_doc.get(k)
            gv = gt_doc.get(k)
            if pv is not None and gv is not None:
                if is_field_correct(pv, gv, k, allow_fuzzy_text=True):
                    tp += 1
                else:
                    fp += 1
                    fn += 1
            elif pv is None and gv is not None:
                fn += 1
            elif pv is not None and gv is None:
                fp += 1

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def bootstrap_f1_ci(
    predictions: list[dict[str, str | None]],
    ground_truths: list[dict[str, str | None]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap 95% confidence interval over documents (Section 10.5)."""
    rng = random.Random(seed)
    n = len(predictions)
    if n == 0:
        raise ValueError("At least one document is required for bootstrap confidence intervals")
    if n != len(ground_truths):
        raise ValueError("predictions and ground_truths must contain the same number of documents")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one")
    scores: list[float] = []
    for _ in range(n_bootstrap):
        idxs = [rng.randrange(n) for _ in range(n)]
        p_sample = [predictions[i] for i in idxs]
        g_sample = [ground_truths[i] for i in idxs]
        scores.append(compute_field_f1(p_sample, g_sample)["f1"])
    scores.sort()
    low, high = np.quantile(scores, [0.025, 0.975])
    return round(float(low), 4), round(float(high), 4)


def compute_macro_field_f1(
    predictions: list[dict[str, str | None]],
    ground_truths: list[dict[str, str | None]],
) -> float:
    """Compute unweighted macro-F1 over the fields present in the documents."""
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must contain the same number of documents")
    fields = sorted(
        {field for document in predictions + ground_truths for field in document if field != "document_type"}
    )
    if not fields:
        raise ValueError("At least one scored field is required for macro-F1")
    scores = [compute_field_f1(predictions, ground_truths, field)["f1"] for field in fields]
    return round(float(np.mean(scores)), 4)


def bootstrap_paired_difference_ci(
    raw_scores: list[float],
    processed_scores: list[float],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return a 95% bootstrap CI for paired per-document raw-minus-processed scores."""
    if not raw_scores or len(raw_scores) != len(processed_scores):
        raise ValueError("Paired score lists must be non-empty and have equal length")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one")
    differences = [raw - processed for raw, processed in zip(raw_scores, processed_scores, strict=True)]
    rng = random.Random(seed)
    n = len(differences)
    means = [sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_bootstrap)]
    low, high = np.quantile(means, [0.025, 0.975])
    return round(float(low), 4), round(float(high), 4)


def compute_preprocessing_benefit(raw_cers: list[float], processed_cers: list[float]) -> float:
    """Compute relative CER/WER reduction: (raw - processed) / raw."""
    if not raw_cers:
        raise ValueError("At least one paired document score is required")
    if len(raw_cers) != len(processed_cers):
        raise ValueError("Raw and processed CER lists must be paired and have equal length")
    raw_mean = float(np.mean(raw_cers)) if raw_cers else 0.0
    proc_mean = float(np.mean(processed_cers)) if processed_cers else 0.0
    if raw_mean <= 0.0:
        return 0.0
    return round((raw_mean - proc_mean) / raw_mean, 4)


def compute_ece(confidences: list[float], accuracies: list[int], n_bins: int = 10) -> float | None:
    """Compute Expected Calibration Error over 10 equal-width bins (Section 10.5)."""
    if not confidences:
        return None
    if len(confidences) != len(accuracies):
        raise ValueError("confidences and accuracies must have the same length")
    if n_bins < 1:
        raise ValueError("n_bins must be at least one")
    if any(not 0.0 <= confidence <= 1.0 for confidence in confidences):
        raise ValueError("confidences must be within [0, 1]")
    if any(accuracy not in (0, 1) for accuracy in accuracies):
        raise ValueError("accuracies must contain only binary values")
    confs = np.asarray(confidences, dtype=np.float64)
    accs = np.asarray(accuracies, dtype=np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(confs))
    for i in range(n_bins):
        mask = (confs >= bin_edges[i]) & (confs <= bin_edges[i + 1] if i == n_bins - 1 else confs < bin_edges[i + 1])
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confs[mask]))
            avg_acc = float(np.mean(accs[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)
