import numpy as np

from fraudguard.training.gate import evaluate_promotion
from fraudguard.training.metrics import (
    compute_metrics,
    expected_cost,
    precision_at_k,
    pr_auc,
    recall_at_fpr,
    roc_auc,
)
from fraudguard.training.threshold import optimal_cost_threshold


def test_perfect_and_random_metrics():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    perfect = y.astype(float)
    assert roc_auc(y, perfect) == 1.0
    assert pr_auc(y, perfect) == 1.0
    assert recall_at_fpr(y, perfect, target_fpr=0.0) == 1.0
    assert precision_at_k(y, perfect, k=3) == 1.0

    m = compute_metrics(y, perfect, threshold=0.5)
    assert m["tp"] == 3 and m["fp"] == 0 and m["fn"] == 0
    assert m["f1"] == 1.0
    assert m["expected_cost"] == 0.0


def test_expected_cost_and_threshold_tradeoff():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    # fraud scores are higher on average; overlapping so threshold matters
    scores = np.clip(rng.normal(0.25 + 0.45 * y, 0.2), 0, 1)

    low = expected_cost(y, scores, 0.05, false_positive_cost=5, false_negative_cost=500)
    high = expected_cost(y, scores, 0.95, false_positive_cost=5, false_negative_cost=500)
    assert low < high

    t = optimal_cost_threshold(
        y, scores, false_positive_cost=5, false_negative_cost=500
    )
    best = expected_cost(y, scores, t, 5, 500)
    assert best <= low and best <= high
    assert 0.0 <= t <= 1.0


def test_recall_at_fpr_respects_budget():
    y = np.array([0, 0, 0, 0, 1, 1, 0, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.7, 0.4, 0.6])
    # at 25% FPR we can flag one negative + top -> recall 0.5 or 1.0
    assert recall_at_fpr(y, scores, target_fpr=0.25) >= 0.5
    assert recall_at_fpr(y, scores, target_fpr=0.0) == 0.0 or recall_at_fpr(
        y, scores, target_fpr=0.0
    ) == 0.0


def test_promotion_gate():
    champ = {"pr_auc": 0.70, "recall": 0.8}
    better = {"pr_auc": 0.75, "recall": 0.8}
    worse = {"pr_auc": 0.65, "recall": 0.8}
    assert evaluate_promotion(champ, better)["promote"] is True
    assert evaluate_promotion(champ, worse)["promote"] is False
    assert evaluate_promotion(champ, better, min_delta=0.10)["promote"] is False
    assert (
        evaluate_promotion(champ, better, floor_metrics={"recall": 0.9})["promote"]
        is False
    )
    nan_chall = {"pr_auc": float("nan"), "recall": 0.8}
    assert evaluate_promotion(champ, nan_chall)["promote"] is False
    # cost metric: lower is better, protected by ranking-quality floor
    champ_cost = {"expected_cost": 1000.0, "pr_auc": 0.70}
    cheaper = {"expected_cost": 800.0, "pr_auc": 0.69}
    assert (
        evaluate_promotion(
            champ_cost,
            cheaper,
            primary_metric="expected_cost",
            lower_is_better=True,
            floor_metrics={"pr_auc": 0.665},
        )["promote"]
        is True
    )
    assert (
        evaluate_promotion(
            champ_cost,
            {"expected_cost": 800.0, "pr_auc": 0.50},
            primary_metric="expected_cost",
            lower_is_better=True,
            floor_metrics={"pr_auc": 0.665},
        )["promote"]
        is False
    )
