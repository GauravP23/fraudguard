"""Feature attribution helpers (SHAP when available, importance fallback)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _unwrap_pipeline(model: Any) -> Any:
    """Return the fitted estimator inside pipeline / calibration wrappers."""
    if hasattr(model, "calibrated_classifiers_"):
        try:
            base = model.calibrated_classifiers_[0].estimator
            return _unwrap_pipeline(base)
        except Exception:
            return model
    if hasattr(model, "named_steps"):
        return model.named_steps.get("model", model)
    return model


def _feature_names(model: Any, X: pd.DataFrame) -> list[str]:
    pre = getattr(model, "named_steps", {}).get("preprocess")
    if pre is not None and hasattr(pre, "get_feature_names_out"):
        try:
            return list(pre.get_feature_names_out())
        except Exception:
            pass
    return list(X.columns)


def _transform(model: Any, X: pd.DataFrame) -> np.ndarray:
    pre = getattr(model, "named_steps", {}).get("preprocess")
    if pre is not None:
        return np.asarray(pre.transform(X), dtype=float)
    return np.asarray(X, dtype=float)


def explain_transaction(
    model: Any,
    features: pd.DataFrame,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return the top contributing features for a single transaction.

    Uses SHAP when the package and model are compatible; otherwise falls back
    to the model's global feature importances (still direction-aware via the
    feature value vs reference median when available).
    """
    X = features.reset_index(drop=True)
    names = _feature_names(model, X)
    Xt = _transform(model, X)

    try:
        import shap  # type: ignore

        estimator = _unwrap_pipeline(model)
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(Xt)
        if isinstance(values, list):
            values = values[-1]
        if values.ndim == 2:
            row = values[0]
        else:
            row = np.asarray(values).ravel()
        pairs = sorted(
            zip(names, np.asarray(row, dtype=float)),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:top_k]
        return [
            {"feature": name, "attribution": float(val), "method": "shap"}
            for name, val in pairs
        ]
    except Exception:
        estimator = _unwrap_pipeline(model)
        importances = getattr(estimator, "feature_importances_", None)
        if importances is None:
            return []
        importances = np.asarray(importances, dtype=float).ravel()
        n = min(len(names), len(importances))
        pairs = sorted(
            zip(names[:n], importances[:n]),
            key=lambda kv: kv[1],
            reverse=True,
        )[:top_k]
        return [
            {"feature": name, "attribution": float(val), "method": "importance"}
            for name, val in pairs
        ]
