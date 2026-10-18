"""Binary decisions with cost 10 * FN + FP; no model or file dependencies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


def validate_inputs(y: ArrayLike, scores: ArrayLike) -> tuple[NDArray, NDArray]:
    labels = np.asarray(y)
    values = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or values.ndim != 1 or labels.shape != values.shape:
        raise ValueError(
            "Labels and scores must be one-dimensional with equal lengths."
        )
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be 0 or 1.")
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite; infinity is reserved for thresholds.")
    return labels.astype(np.int64), values


def confusion_counts(
    y: ArrayLike, scores: ArrayLike, threshold: float
) -> dict[str, int]:
    labels, values = validate_inputs(y, scores)
    if np.isnan(threshold):
        raise ValueError("Threshold cannot be NaN.")
    predicted = values >= threshold
    positive = labels == 1
    return {
        "TP": int(np.count_nonzero(predicted & positive)),
        "FP": int(np.count_nonzero(predicted & ~positive)),
        "FN": int(np.count_nonzero(~predicted & positive)),
        "TN": int(np.count_nonzero(~predicted & ~positive)),
    }


def cost(fn: int, fp: int) -> int:
    return 10 * fn + fp


def decision_metrics(y: ArrayLike, scores: ArrayLike, threshold: float) -> dict:
    counts = confusion_counts(y, scores, threshold)
    tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
    return {
        **counts,
        "C": cost(fn, fp),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision_undefined_reason": "TP + FP = 0: no positive predictions."
        if tp + fp == 0
        else None,
        "recall_undefined_reason": "TP + FN = 0: no positive labels."
        if tp + fn == 0
        else None,
    }


def threshold_candidates(y: ArrayLike, scores: ArrayLike) -> pd.DataFrame:
    """All unique scores and +inf, descending; O(n log n) time, O(n) memory."""
    labels, values = validate_inputs(y, scores)
    order = np.argsort(-values, kind="stable")
    sorted_scores = values[order]
    # A threshold includes the whole equal-score group, including its last item.
    ends = (
        np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
        if len(values)
        else np.array([], dtype=int)
    )
    tp = np.r_[0, np.cumsum(labels[order], dtype=np.int64)[ends]]
    predicted_count = np.r_[0, ends + 1]
    fp = predicted_count - tp
    fn = int(labels.sum()) - tp
    tn = len(labels) - int(labels.sum()) - fp
    return pd.DataFrame(
        {
            "threshold": np.r_[np.inf, sorted_scores[ends]],
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "C": 10 * fn + fp,
        }
    )


def optimal_threshold(candidates: pd.DataFrame) -> float:
    """Largest threshold among exact minimum-cost candidates, regardless of row order."""
    minimum = candidates["C"].min()
    return float(candidates.loc[candidates["C"] == minimum, "threshold"].max())
