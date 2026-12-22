"""Config-driven drift detection across features, predictions and performance."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.features.engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from fraudguard.monitoring.domain_classifier import domain_drift_check
from fraudguard.monitoring.stats import (
    categorical_psi,
    chi2_test,
    ks_test,
    psi,
    severity_from_thresholds,
    wasserstein_normalized,
)

SEVERITY_RANK = {"ok": 0, "warn": 1, "critical": 2}


@dataclass
class DriftResult:
    feature: str
    kind: str
    metric: str
    value: float
    severity: str
    warn_threshold: float | None = None
    critical_threshold: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def drifted(self) -> bool:
        return self.severity != "ok"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["drifted"] = self.drifted
        return d


def _max_severity(a: str, b: str) -> str:
    return a if SEVERITY_RANK[a] >= SEVERITY_RANK[b] else b


def detect_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    policies: dict[str, Any] | None = None,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> list[DriftResult]:
    """Run univariate drift tests on every shared feature column."""
    policies = policies or {}
    windows = policies.get("windows") or {}
    exclude = set(windows.get("exclude_features", ["step"]))
    if numeric_cols is None:
        numeric_cols = [c for c in NUMERIC_FEATURES if c not in exclude]
    if categorical_cols is None:
        categorical_cols = [c for c in CATEGORICAL_FEATURES if c not in exclude]
    bins = int(windows.get("psi_bins", 10))

    num_pol = policies.get("numeric", {})
    cat_pol = policies.get("categorical", {})
    results: list[DriftResult] = []

    psi_warn = float(num_pol.get("psi", {}).get("warn", 0.10))
    psi_crit = float(num_pol.get("psi", {}).get("critical", 0.25))
    ks_pol = num_pol.get("ks", {}).get("statistic", {})
    ks_warn = float(ks_pol.get("warn", 0.08))
    ks_crit = float(ks_pol.get("critical", 0.15))
    w_warn = float(num_pol.get("wasserstein", {}).get("warn", 0.10))
    w_crit = float(num_pol.get("wasserstein", {}).get("critical", 0.25))

    for col in numeric_cols:
        if col not in reference.columns or col not in current.columns:
            continue
        ref = reference[col].to_numpy(dtype=float)
        cur = current[col].to_numpy(dtype=float)

        value = psi(ref, cur, bins=bins)
        results.append(
            DriftResult(
                feature=col,
                kind="numeric",
                metric="psi",
                value=value,
                severity=severity_from_thresholds(value, psi_warn, psi_crit),
                warn_threshold=psi_warn,
                critical_threshold=psi_crit,
            )
        )

        ks = ks_test(ref, cur)
        results.append(
            DriftResult(
                feature=col,
                kind="numeric",
                metric="ks",
                value=ks["statistic"],
                severity=severity_from_thresholds(ks["statistic"], ks_warn, ks_crit),
                warn_threshold=ks_warn,
                critical_threshold=ks_crit,
                extra={"p_value": ks["p_value"]},
            )
        )

        w = wasserstein_normalized(ref, cur)
        results.append(
            DriftResult(
                feature=col,
                kind="numeric",
                metric="wasserstein",
                value=w,
                severity=severity_from_thresholds(w, w_warn, w_crit),
                warn_threshold=w_warn,
                critical_threshold=w_crit,
            )
        )

    c_psi_warn = float(cat_pol.get("psi", {}).get("warn", 0.10))
    c_psi_crit = float(cat_pol.get("psi", {}).get("critical", 0.25))
    chi_p_warn = float(cat_pol.get("chi2", {}).get("p_value_warn", 0.01))

    for col in categorical_cols:
        if col not in reference.columns or col not in current.columns:
            continue
        ref = reference[col].astype(str).to_numpy()
        cur = current[col].astype(str).to_numpy()

        value = categorical_psi(ref, cur)
        results.append(
            DriftResult(
                feature=col,
                kind="categorical",
                metric="psi",
                value=value,
                severity=severity_from_thresholds(value, c_psi_warn, c_psi_crit),
                warn_threshold=c_psi_warn,
                critical_threshold=c_psi_crit,
            )
        )

        chi = chi2_test(ref, cur)
        p = chi["p_value"]
        if p < chi_p_warn / 100.0:
            sev = "critical"
        elif p < chi_p_warn:
            sev = "warn"
        else:
            sev = "ok"
        results.append(
            DriftResult(
                feature=col,
                kind="categorical",
                metric="chi2_p_value",
                value=p,
                severity=sev,
                warn_threshold=chi_p_warn,
                critical_threshold=chi_p_warn / 100.0,
                extra={"chi2_statistic": chi["statistic"], "dof": chi["dof"]},
            )
        )

    return results


def detect_prediction_drift(
    reference_scores: np.ndarray | list[float],
    current_scores: np.ndarray | list[float],
    policies: dict[str, Any] | None = None,
) -> DriftResult:
    policies = policies or {}
    bins = int((policies.get("windows") or {}).get("psi_bins", 10))
    pol = policies.get("prediction", {}).get("psi", {})
    warn = float(pol.get("warn", 0.10))
    crit = float(pol.get("critical", 0.25))
    value = psi(reference_scores, current_scores, bins=bins)
    return DriftResult(
        feature="prediction_score",
        kind="prediction",
        metric="psi",
        value=value,
        severity=severity_from_thresholds(value, warn, crit),
        warn_threshold=warn,
        critical_threshold=crit,
    )


def detect_performance_drift(
    baseline_metrics: dict[str, Any],
    current_metrics: dict[str, Any],
    policies: dict[str, Any] | None = None,
    metric_name: str = "pr_auc",
) -> list[DriftResult]:
    """Flag relative drops in the primary performance metric."""
    policies = policies or {}
    pol = policies.get("performance", {}).get(
        f"{metric_name}_relative_drop", {}
    )
    warn = float(pol.get("warn", 0.10))
    crit = float(pol.get("critical", 0.20))

    base = baseline_metrics.get(metric_name)
    cur = current_metrics.get(metric_name)
    if base is None or cur is None:
        return []
    try:
        base_f, cur_f = float(base), float(cur)
    except (TypeError, ValueError):
        return []
    if not np.isfinite(base_f) or not np.isfinite(cur_f) or base_f <= 0:
        return []

    rel_drop = (base_f - cur_f) / base_f
    severity = "ok"
    if rel_drop >= crit:
        severity = "critical"
    elif rel_drop >= warn:
        severity = "warn"
    return [
        DriftResult(
            feature=metric_name,
            kind="performance",
            metric="relative_drop",
            value=float(rel_drop),
            severity=severity,
            warn_threshold=warn,
            critical_threshold=crit,
            extra={"baseline": base_f, "current": cur_f},
        )
    ]


def analyze_drift(
    reference_features: pd.DataFrame,
    current_features: pd.DataFrame,
    policies: dict[str, Any] | None = None,
    reference_scores: np.ndarray | list[float] | None = None,
    current_scores: np.ndarray | list[float] | None = None,
    baseline_metrics: dict[str, Any] | None = None,
    current_metrics: dict[str, Any] | None = None,
    include_multivariate: bool = True,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Full drift report as a JSON-serialisable dictionary."""
    policies = policies or {}
    results: list[DriftResult] = []

    results.extend(
        detect_feature_drift(
            reference_features,
            current_features,
            policies,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
        )
    )

    if reference_scores is not None and current_scores is not None:
        results.append(
            detect_prediction_drift(reference_scores, current_scores, policies)
        )

    if baseline_metrics is not None and current_metrics is not None:
        results.extend(
            detect_performance_drift(baseline_metrics, current_metrics, policies)
        )

    if include_multivariate:
        mv_pol = policies.get("multivariate", {}).get("domain_classifier", {})
        exclude = set(
            (policies.get("windows") or {}).get("exclude_features", ["step"])
        )
        mv_ref = reference_features.drop(
            columns=[c for c in exclude if c in reference_features.columns]
        )
        mv_cur = current_features.drop(
            columns=[c for c in exclude if c in current_features.columns]
        )
        mv = domain_drift_check(mv_ref, mv_cur, mv_pol)
        if np.isfinite(mv["auc"]):
            results.append(
                DriftResult(
                    feature="multivariate",
                    kind="multivariate",
                    metric="domain_classifier_auc",
                    value=float(mv["auc"]),
                    severity=mv["severity"],
                    warn_threshold=float(mv_pol.get("auc_warn", 0.60)),
                    critical_threshold=float(mv_pol.get("auc_critical", 0.75)),
                )
            )

    overall = "ok"
    for r in results:
        overall = _max_severity(overall, r.severity)

    drifted_features = sorted(
        {r.feature for r in results if r.drifted and r.kind in {"numeric", "categorical"}}
    )
    drifted_metrics = sorted(
        {f"{r.kind}:{r.feature}:{r.metric}" for r in results if r.drifted}
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overall_severity": overall,
        "drifted": overall != "ok",
        "drifted_features": drifted_features,
        "drifted_metrics": drifted_metrics,
        "results": [r.to_dict() for r in results],
    }
