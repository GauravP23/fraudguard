"""Multivariate drift check via a domain classifier.

Train a classifier to distinguish reference rows (label 0) from current rows
(label 1). If it can tell them apart much better than chance (AUC >> 0.5),
the joint feature distribution has shifted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def _prepare_numeric(
    reference: pd.DataFrame, current: pd.DataFrame, max_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    ref = reference.copy()
    cur = current.copy()
    if len(ref) > max_rows:
        ref = ref.sample(n=max_rows, random_state=0)
    if len(cur) > max_rows:
        cur = cur.sample(n=max_rows, random_state=0)

    combined = pd.concat([ref, cur], axis=0, ignore_index=True)
    # encode categoricals as dummies; numeric stay as-is
    combined = pd.get_dummies(combined, dummy_na=False)
    combined = combined.apply(pd.to_numeric, errors="coerce")
    combined = combined.fillna(combined.median(numeric_only=True)).fillna(0.0)
    X = combined.to_numpy(dtype=float)
    return X[: len(ref)], X[len(ref) :]


def domain_classifier_auc(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    random_state: int = 42,
    max_rows: int = 20_000,
) -> float:
    """AUC of a classifier separating reference from current rows.

    0.5 means indistinguishable (no multivariate drift); >= 0.6 suggests drift.
    Returns NaN when there is not enough data.
    """
    if reference.empty or current.empty:
        return float("nan")

    X_ref, X_cur = _prepare_numeric(reference, current, max_rows)
    X = np.vstack([X_ref, X_cur])
    y = np.concatenate(
        [np.zeros(len(X_ref), dtype=int), np.ones(len(X_cur), dtype=int)]
    )

    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=random_state, stratify=y
        )
    except ValueError:
        return float("nan")

    clf = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=random_state,
        early_stopping=False,
    )
    clf.fit(X_tr, y_tr)
    prob = clf.predict_proba(X_te)[:, 1]
    if len(np.unique(y_te)) < 2:
        return float("nan")
    return float(roc_auc_score(y_te, prob))


def domain_drift_check(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    policies: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the domain classifier and classify severity against policy."""
    policies = policies or {}
    auc_warn = float(policies.get("auc_warn", 0.60))
    auc_critical = float(policies.get("auc_critical", 0.75))
    auc = domain_classifier_auc(reference, current)
    if not np.isfinite(auc):
        return {"auc": float("nan"), "severity": "ok", "drifted": False}
    if auc >= auc_critical:
        severity = "critical"
    elif auc >= auc_warn:
        severity = "warn"
    else:
        severity = "ok"
    return {"auc": auc, "severity": severity, "drifted": severity != "ok"}
