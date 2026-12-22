"""Feature engineering for fraud detection.

Two layers:
1. ``build_features`` maps raw PaySim columns -> row-local model features.
   Every feature depends only on the transaction itself, so offline training
   and online single-row scoring produce identical values (no train/serve
   skew and no time-trending cumulative counters).
2. ``make_preprocessor`` builds the sklearn preprocessing pipeline that
   persists as part of the model artifact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "isFraud"

CATEGORICAL_FEATURES = ["type"]
NUMERIC_FEATURES = [
    "amount_log",
    "oldbalanceOrg_log",
    "newbalanceOrig_log",
    "oldbalanceDest_log",
    "newbalanceDest_log",
    "balance_delta_orig",
    "balance_delta_dest",
    "orig_balance_zero_after",
    "amount_to_oldbalance",
    "amount_to_dest_balance",
    "dest_balance_zero_before",
    "balance_mismatch_orig",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

_EPS = 1e-6


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw PaySim rows into the model feature frame (leak-free)."""
    out = pd.DataFrame(index=df.index)

    out["type"] = df["type"].astype(str)

    amount = df["amount"].astype(float).clip(lower=0)
    old_org = df["oldbalanceOrg"].astype(float).clip(lower=0)
    new_org = df["newbalanceOrig"].astype(float).clip(lower=0)
    old_dest = df["oldbalanceDest"].astype(float).clip(lower=0)
    new_dest = df["newbalanceDest"].astype(float).clip(lower=0)

    out["amount_log"] = np.log1p(amount)
    out["oldbalanceOrg_log"] = np.log1p(old_org)
    out["newbalanceOrig_log"] = np.log1p(new_org)
    out["oldbalanceDest_log"] = np.log1p(old_dest)
    out["newbalanceDest_log"] = np.log1p(new_dest)

    out["balance_delta_orig"] = old_org - new_org
    out["balance_delta_dest"] = new_dest - old_dest
    out["orig_balance_zero_after"] = (new_org == 0).astype(float)

    # amount relative to balances: fraud tends to drain the origin account and
    # hit destinations with an empty balance
    out["amount_to_oldbalance"] = np.clip(amount / (old_org + _EPS), 0.0, 5.0)
    out["amount_to_dest_balance"] = np.clip(amount / (old_dest + _EPS), 0.0, 5.0)
    out["dest_balance_zero_before"] = (old_dest == 0).astype(float)
    # accounts should satisfy old - amount == new; deviations are suspicious
    out["balance_mismatch_orig"] = old_org - amount - new_org

    return out[ALL_FEATURES].reset_index(drop=True)


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_feature_pipeline() -> Pipeline:
    return Pipeline(steps=[("preprocess", make_preprocessor())])
