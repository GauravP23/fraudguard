"""Evaluation metrics for imbalanced fraud detection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)


def _as_arrays(y_true: Any, y_prob: Any) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true).astype(int).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    return yt, yp


def roc_auc(y_true: Any, y_prob: Any) -> float:
    yt, yp = _as_arrays(y_true, y_prob)
    if yt.min() == yt.max():
        return float("nan")
    return float(roc_auc_score(yt, yp))


def pr_auc(y_true: Any, y_prob: Any) -> float:
    """Average precision (area under PR curve)."""
    yt, yp = _as_arrays(y_true, y_prob)
    if yt.min() == yt.max():
        return float("nan")
    return float(average_precision_score(yt, yp))


def brier_score(y_true: Any, y_prob: Any) -> float:
    yt, yp = _as_arrays(y_true, y_prob)
    return float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0)))


def recall_at_fpr(y_true: Any, y_prob: Any, target_fpr: float = 0.01) -> float:
    """Maximum recall achievable at or below ``target_fpr``."""
    yt, yp = _as_arrays(y_true, y_prob)
    neg = yt == 0
    if neg.sum() == 0 or yt.sum() == 0:
        return float("nan")
    thresholds = np.unique(yp)
    # precision_recall_curve returns thresholds ascending; we need FPR per threshold
    order = np.argsort(-yp, kind="mergesort")
    yt_sorted = yt[order]
    tp = np.cumsum(yt_sorted == 1)
    fp = np.cumsum(yt_sorted == 0)
    recall = tp / max(yt.sum(), 1)
    fpr = fp / max(neg.sum(), 1)
    valid = fpr <= target_fpr
    if not np.any(valid):
        return 0.0
    return float(recall[valid].max())


def precision_recall_at_threshold(
    y_true: Any, y_prob: Any, threshold: float
) -> dict[str, float]:
    yt, yp = _as_arrays(y_true, y_prob)
    pred = (yp >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (yt == 1)))
    fp = int(np.sum((pred == 1) & (yt == 0)))
    tn = int(np.sum((pred == 0) & (yt == 0)))
    fn = int(np.sum((pred == 0) & (yt == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def expected_cost(
    y_true: Any,
    y_prob: Any,
    threshold: float,
    false_positive_cost: float = 5.0,
    false_negative_cost: float = 500.0,
) -> float:
    """Total expected cost at a decision threshold."""
    counts = precision_recall_at_threshold(y_true, y_prob, threshold)
    return float(
        counts["fp"] * false_positive_cost + counts["fn"] * false_negative_cost
    )


def compute_metrics(
    y_true: Any,
    y_prob: Any,
    threshold: float = 0.5,
    false_positive_cost: float = 5.0,
    false_negative_cost: float = 500.0,
    target_fpr: float = 0.01,
) -> dict[str, Any]:
    """Full metric bundle used for validation, test and monitoring windows."""
    counts = precision_recall_at_threshold(y_true, y_prob, threshold)
    metrics: dict[str, Any] = {
        "roc_auc": roc_auc(y_true, y_prob),
        "pr_auc": pr_auc(y_true, y_prob),
        "brier": brier_score(y_true, y_prob),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, y_prob, target_fpr),
        "expected_cost": expected_cost(
            y_true, y_prob, threshold, false_positive_cost, false_negative_cost
        ),
        "n_samples": int(len(np.asarray(y_true).ravel())),
        "n_positives": int(np.asarray(y_true).astype(int).sum()),
    }
    metrics.update(counts)
    return metrics


def precision_at_k(y_true: Any, y_prob: Any, k: int) -> float:
    """Precision among the top-k highest-scored transactions."""
    yt, yp = _as_arrays(y_true, y_prob)
    if k <= 0:
        return 0.0
    idx = np.argsort(-yp, kind="mergesort")[: min(k, len(yt))]
    return float(yt[idx].mean()) if len(idx) else 0.0


def pr_curve(y_true: Any, y_prob: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt, yp = _as_arrays(y_true, y_prob)
    return precision_recall_curve(yt, yp)
