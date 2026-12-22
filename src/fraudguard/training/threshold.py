"""Cost-based decision threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np

from fraudguard.training.metrics import expected_cost


def optimal_cost_threshold(
    y_true: Any,
    y_prob: Any,
    false_positive_cost: float = 5.0,
    false_negative_cost: float = 500.0,
) -> float:
    """Pick the threshold that minimises expected total cost.

    Evaluates candidate thresholds derived from the score distribution plus a
    coefficient sweep so it works even when the positive class is tiny.
    """
    yt = np.asarray(y_true).astype(int).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    if len(yt) == 0:
        return 0.5

    # candidate thresholds: quantiles of the scores + a uniform grid
    quantiles = np.linspace(0.50, 0.999, 200)
    q_thresholds = np.unique(np.quantile(yp, quantiles))
    grid = np.linspace(0.01, 0.99, 99)
    candidates = np.unique(np.concatenate([q_thresholds, grid]))
    if len(candidates) == 0:
        return 0.5

    best_threshold = 0.5
    best_cost = expected_cost(
        yt, yp, 0.5, false_positive_cost, false_negative_cost
    )
    for t in candidates:
        c = expected_cost(yt, yp, float(t), false_positive_cost, false_negative_cost)
        if c < best_cost - 1e-9:
            best_cost = c
            best_threshold = float(t)
    return float(best_threshold)
