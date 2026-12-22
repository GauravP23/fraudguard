"""Univariate drift statistics."""

from __future__ import annotations

import numpy as np
from scipy import stats


def _clean(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def severity_from_thresholds(
    value: float,
    warn: float,
    critical: float,
    higher_is_worse: bool = True,
) -> str:
    """Classify a metric into ok / warn / critical."""
    if value is None or not np.isfinite(value):
        return "ok"
    if higher_is_worse:
        if value >= critical:
            return "critical"
        if value >= warn:
            return "warn"
        return "ok"
    if value <= critical:
        return "critical"
    if value <= warn:
        return "warn"
    return "ok"


def psi(
    expected: np.ndarray | list[float],
    actual: np.ndarray | list[float],
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Population Stability Index for continuous features.

    Bins are derived from the reference distribution's quantiles; values of the
    current window outside the reference range are clipped into the edge bins.
    """
    exp = _clean(expected)
    act = _clean(actual)
    if len(exp) < 2 or len(act) < 2:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 3:
        # constant / near-constant reference feature: compare means instead
        scale = np.std(exp) + eps
        return float(abs(np.mean(act) - np.mean(exp)) / scale)

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(np.clip(act, edges[0], edges[-1]), bins=edges)

    exp_prop = exp_counts / max(exp_counts.sum(), 1)
    act_prop = act_counts / max(act_counts.sum(), 1)
    exp_prop = np.clip(exp_prop, eps, None)
    act_prop = np.clip(act_prop, eps, None)

    return float(np.sum((act_prop - exp_prop) * np.log(act_prop / exp_prop)))


def categorical_psi(
    expected: np.ndarray | list,
    actual: np.ndarray | list,
    eps: float = 1e-6,
) -> float:
    """PSI for categorical features using the union of observed categories."""
    exp = np.asarray(expected, dtype=object).ravel()
    act = np.asarray(actual, dtype=object).ravel()
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    categories = sorted({*exp.tolist(), *act.tolist()}, key=str)
    exp_prop = np.array([(exp == c).mean() for c in categories], dtype=float)
    act_prop = np.array([(act == c).mean() for c in categories], dtype=float)
    exp_prop = np.clip(exp_prop, eps, None)
    act_prop = np.clip(act_prop, eps, None)
    return float(np.sum((act_prop - exp_prop) * np.log(act_prop / exp_prop)))


def ks_test(
    expected: np.ndarray | list[float],
    actual: np.ndarray | list[float],
) -> dict[str, float]:
    exp = _clean(expected)
    act = _clean(actual)
    if len(exp) < 2 or len(act) < 2:
        return {"statistic": 0.0, "p_value": 1.0}
    res = stats.ks_2samp(exp, act)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}


def chi2_test(
    expected: np.ndarray | list,
    actual: np.ndarray | list,
) -> dict[str, float]:
    """Two-sample chi-square on count tables over the union of categories."""
    exp = np.asarray(expected, dtype=object).ravel()
    act = np.asarray(actual, dtype=object).ravel()
    if len(exp) == 0 or len(act) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "dof": 0}
    categories = sorted({*exp.tolist(), *act.tolist()}, key=str)
    exp_counts = np.array([(exp == c).sum() for c in categories], dtype=float)
    act_counts = np.array([(act == c).sum() for c in categories], dtype=float)
    if len(categories) < 2:
        return {"statistic": 0.0, "p_value": 1.0, "dof": 0}
    table = np.vstack([exp_counts, act_counts])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return {"statistic": float(chi2), "p_value": float(p), "dof": int(dof)}


def wasserstein_normalized(
    expected: np.ndarray | list[float],
    actual: np.ndarray | list[float],
    eps: float = 1e-9,
) -> float:
    """Wasserstein-1 distance normalized by the reference standard deviation."""
    exp = _clean(expected)
    act = _clean(actual)
    if len(exp) < 2 or len(act) < 2:
        return 0.0
    dist = stats.wasserstein_distance(exp, act)
    scale = float(np.std(exp)) + eps
    return float(dist / scale)
