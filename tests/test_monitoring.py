import numpy as np

from fraudguard.data.drift import DriftScenario, inject_drift
from fraudguard.data.paysim import generate_synthetic_paysim
from fraudguard.features.engineering import build_features
from fraudguard.monitoring.drift_detector import (
    analyze_drift,
    detect_performance_drift,
    detect_prediction_drift,
)
from fraudguard.monitoring.stats import (
    categorical_psi,
    chi2_test,
    ks_test,
    psi,
    severity_from_thresholds,
    wasserstein_normalized,
)


def test_psi_zero_for_identical_and_high_for_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    b = rng.normal(0, 1, 5000)
    shifted = rng.normal(2.5, 1, 5000)
    assert psi(a, a) == 0.0
    assert psi(a, b) < 0.05
    assert psi(a, shifted) > 0.25


def test_psi_constant_reference_is_safe():
    a = np.ones(100)
    b = np.ones(100)
    assert psi(a, b) == 0.0


def test_categorical_psi_and_chi2():
    a = np.array(["A"] * 500 + ["B"] * 500)
    b = np.array(["A"] * 500 + ["B"] * 500)
    shifted = np.array(["A"] * 900 + ["B"] * 100)
    assert categorical_psi(a, b) < 1e-6
    assert categorical_psi(a, shifted) > 0.1
    assert chi2_test(a, b)["p_value"] > 0.05
    assert chi2_test(a, shifted)["p_value"] < 0.001


def test_ks_and_wasserstein():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 3000)
    b = rng.normal(0, 1, 3000)
    s = rng.normal(1.5, 1, 3000)
    assert ks_test(a, b)["p_value"] > 0.01
    assert ks_test(a, s)["p_value"] < 0.001
    assert wasserstein_normalized(a, b) < 0.1
    assert wasserstein_normalized(a, s) > 0.5


def test_severity_thresholds():
    assert severity_from_thresholds(0.05, 0.1, 0.25) == "ok"
    assert severity_from_thresholds(0.15, 0.1, 0.25) == "warn"
    assert severity_from_thresholds(0.30, 0.1, 0.25) == "critical"


def test_drift_detector_flags_covariate_shift_not_control():
    df = generate_synthetic_paysim(n_rows=8000, fraud_rate=0.03, seed=11)
    ref_raw = df.iloc[:4000].reset_index(drop=True)
    cur_raw = df.iloc[4000:].reset_index(drop=True)

    ref = build_features(ref_raw)
    cur_control = build_features(cur_raw)
    cur_shifted = build_features(
        inject_drift(cur_raw, DriftScenario.COVARIATE_SHIFT, strength=0.8, seed=9)
    )

    policies = {
        "numeric": {
            "psi": {"warn": 0.10, "critical": 0.25},
            "ks": {"statistic": {"warn": 0.08, "critical": 0.15}},
            "wasserstein": {"warn": 0.10, "critical": 0.25},
        },
        "categorical": {
            "psi": {"warn": 0.10, "critical": 0.25},
            "chi2": {"p_value_warn": 0.01},
        },
        "prediction": {"psi": {"warn": 0.10, "critical": 0.25}},
        "multivariate": {"domain_classifier": {"auc_warn": 0.60, "auc_critical": 0.75}},
        "performance": {"pr_auc_relative_drop": {"warn": 0.10, "critical": 0.20}},
        "windows": {"psi_bins": 10},
    }

    control = analyze_drift(
        ref, cur_control, policies, include_multivariate=True
    )
    shifted = analyze_drift(
        ref, cur_shifted, policies, include_multivariate=True
    )

    assert control["overall_severity"] == "ok"
    assert shifted["overall_severity"] in {"warn", "critical"}
    assert "amount_log" in shifted["drifted_features"]
    assert "multivariate" not in shifted["drifted_features"] or shifted["drifted"]


def test_prediction_and_performance_drift_helpers():
    rng = np.random.default_rng(3)
    ref = rng.normal(0.1, 0.05, 4000).clip(0, 1)
    cur = rng.normal(0.4, 0.05, 4000).clip(0, 1)
    policies = {
        "prediction": {"psi": {"warn": 0.10, "critical": 0.25}},
        "performance": {"pr_auc_relative_drop": {"warn": 0.10, "critical": 0.20}},
    }
    pred = detect_prediction_drift(ref, cur, policies)
    assert pred.severity == "critical"

    perf = detect_performance_drift(
        {"pr_auc": 0.80}, {"pr_auc": 0.55}, policies
    )
    assert len(perf) == 1
    assert perf[0].severity == "critical"
    assert detect_performance_drift({"pr_auc": 0.8}, {"pr_auc": 0.78}, policies)[0].severity == "ok"
