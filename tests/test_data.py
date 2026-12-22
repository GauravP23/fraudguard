import pandas as pd

from fraudguard.data.drift import DriftScenario, inject_drift
from fraudguard.data.paysim import (
    RAW_COLUMNS,
    generate_synthetic_paysim,
    temporal_split,
)
from fraudguard.features.engineering import ALL_FEATURES, TARGET, build_features


def test_synthetic_schema_and_order():
    df = generate_synthetic_paysim(n_rows=3000, fraud_rate=0.02, seed=7)
    assert list(df.columns) == RAW_COLUMNS
    assert len(df) == 3000
    assert set(df["type"]).issubset({"PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"})
    assert df["isFraud"].isin([0, 1]).all()
    assert 0.0 < df["isFraud"].mean() < 0.1
    # chronological order
    assert df["step"].is_monotonic_increasing
    # fraud drains the origin account
    fraud = df[df["isFraud"] == 1]
    assert (fraud["amount"] <= fraud["oldbalanceOrg"] + 1e-6).all()


def test_temporal_split_sizes_and_no_leakage():
    df = generate_synthetic_paysim(n_rows=2000, fraud_rate=0.05, seed=1)
    split = temporal_split(df, train_frac=0.7, val_frac=0.15)
    assert len(split.train) + len(split.val) + len(split.test) == len(df)
    assert len(split.train) == 1400
    assert len(split.val) == 300
    assert len(split.test) == 300
    assert split.train["step"].max() <= split.val["step"].min()
    assert split.val["step"].max() <= split.test["step"].min()


def test_build_features_shape_and_no_nans():
    df = generate_synthetic_paysim(n_rows=500, fraud_rate=0.05, seed=2)
    feats = build_features(df)
    assert list(feats.columns) == ALL_FEATURES
    assert len(feats) == 500
    assert not feats.isna().any().any()
    assert TARGET not in feats.columns


def test_feature_engineering_single_row():
    df = generate_synthetic_paysim(n_rows=50, fraud_rate=0.1, seed=3)
    row = df.iloc[[0]]
    feats = build_features(row)
    assert len(feats) == 1
    assert list(feats.columns) == ALL_FEATURES


def test_inject_drift_scenarios():
    df = generate_synthetic_paysim(n_rows=4000, fraud_rate=0.03, seed=4)
    none = inject_drift(df, DriftScenario.NONE, strength=1.0)
    pd.testing.assert_frame_equal(df, none)

    cov = inject_drift(df, DriftScenario.COVARIATE_SHIFT, strength=1.0, seed=5)
    assert cov["amount"].mean() > df["amount"].mean() * 1.3

    concept = inject_drift(df, DriftScenario.CONCEPT_SHIFT, strength=1.0, seed=5)
    assert not concept["isFraud"].equals(df["isFraud"])

    noisy = inject_drift(df, DriftScenario.LABEL_NOISE, strength=1.0, seed=5)
    assert not noisy["isFraud"].equals(df["isFraud"])
