"""Training, calibration and evaluation of the fraud classifier."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraudguard.data.paysim import temporal_split
from fraudguard.features.engineering import (
    ALL_FEATURES,
    TARGET,
    build_features,
    make_preprocessor,
)
from fraudguard.training.metrics import compute_metrics
from fraudguard.training.threshold import optimal_cost_threshold

try:  # optional dependency
    import lightgbm as lgb  # type: ignore
except Exception:  # pragma: no cover - optional
    lgb = None


@dataclass
class TrainConfig:
    model_kind: str = "auto"
    calibrate: bool = True
    n_splits: int = 3
    random_state: int = 42
    false_negative_cost: float = 500.0
    false_positive_cost: float = 5.0
    primary_metric: str = "pr_auc"

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "TrainConfig":
        model_cfg = cfg.get("model", {})
        cost_cfg = cfg.get("cost", {})
        return cls(
            model_kind=str(model_cfg.get("candidate", "auto")),
            calibrate=bool(model_cfg.get("calibrate", True)),
            n_splits=int(model_cfg.get("n_splits", 3)),
            random_state=int(model_cfg.get("random_state", 42)),
            false_negative_cost=float(cost_cfg.get("false_negative_cost", 500.0)),
            false_positive_cost=float(cost_cfg.get("false_positive_cost", 5.0)),
            primary_metric="pr_auc",
        )


@dataclass
class TrainResult:
    model: Any
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)
    val_metrics: dict[str, Any] = field(default_factory=dict)
    test_metrics: dict[str, Any] = field(default_factory=dict)
    baseline_test_metrics: dict[str, Any] = field(default_factory=dict)


def resolve_model_kind(kind: str = "auto") -> str:
    if kind == "auto":
        return "lightgbm" if lgb is not None else "sklearn"
    if kind in {"lightgbm", "sklearn", "logistic"}:
        if kind == "lightgbm" and lgb is None:
            return "sklearn"
        return kind
    raise ValueError(f"Unknown model kind: {kind}")


def _build_estimator(kind: str, random_state: int = 42) -> Any:
    if kind == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    if kind == "logistic":
        return LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=random_state
        )
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        class_weight="balanced",
        random_state=random_state,
        early_stopping=False,
    )


def _build_pipeline(kind: str, random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor()),
            ("model", _build_estimator(kind, random_state)),
        ]
    )


def _fit_candidate(
    X: pd.DataFrame,
    y: np.ndarray,
    kind: str,
    cfg: TrainConfig,
) -> Any:
    pipeline = _build_pipeline(kind, cfg.random_state)
    if cfg.calibrate and int(y.sum()) >= cfg.n_splits * 2:
        try:
            calibrated = CalibratedClassifierCV(
                estimator=pipeline,
                method="sigmoid",
                cv=cfg.n_splits,
            )
            calibrated.fit(X, y)
            return calibrated
        except Exception:
            # calibration is best-effort; fall through to uncalibrated model
            pass
    pipeline.fit(X, y)
    return pipeline


def _predict_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 in classes:
        return np.asarray(proba[:, classes.index(1)], dtype=float)
    return np.zeros(len(X), dtype=float)


def _evaluate(
    model: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    threshold: float,
    cfg: TrainConfig,
) -> dict[str, Any]:
    prob = _predict_proba(model, X)
    return compute_metrics(
        y_true=y,
        y_prob=prob,
        threshold=threshold,
        false_positive_cost=cfg.false_positive_cost,
        false_negative_cost=cfg.false_negative_cost,
    )


def _try_log_mlflow(result: TrainResult, cfg: TrainConfig, log_model: bool = False) -> None:
    try:
        import mlflow  # type: ignore
        import mlflow.sklearn  # type: ignore
    except Exception:  # pragma: no cover - optional
        return

    try:
        mlflow.set_experiment("fraudguard")
        with mlflow.start_run(run_name=f"train-{result.metadata.get('model_kind', 'model')}"):
            mlflow.log_params(
                {
                    "model_kind": result.metadata.get("model_kind"),
                    "calibrate": cfg.calibrate,
                    "threshold": result.threshold,
                    "false_positive_cost": cfg.false_positive_cost,
                    "false_negative_cost": cfg.false_negative_cost,
                }
            )
            for prefix, metrics in (
                ("val", result.val_metrics),
                ("test", result.test_metrics),
                ("baseline_test", result.baseline_test_metrics),
            ):
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(f"{prefix}_{key}", float(value))
            if log_model:
                mlflow.sklearn.log_model(result.model, "model")
    except Exception:
        # MLflow is optional for local runs; never fail training on tracking errors
        pass


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    cfg: TrainConfig | None = None,
    log_to_mlflow: bool = False,
) -> TrainResult:
    """Train candidate + baseline, tune threshold on validation, evaluate on test."""
    cfg = cfg or TrainConfig()
    started = time.time()

    if val_df is None:
        if test_df is not None:
            raise ValueError("val_df is required when test_df is provided")
        split = temporal_split(train_df)
        train_df, val_df, test_df = split.train, split.val, split.test

    X_train = build_features(train_df)
    y_train = train_df[TARGET].to_numpy().astype(int)
    X_val = build_features(val_df)
    y_val = val_df[TARGET].to_numpy().astype(int)

    if y_train.min() == y_train.max():
        raise ValueError("Training data contains a single class; cannot train.")

    kind = resolve_model_kind(cfg.model_kind)
    model = _fit_candidate(X_train, y_train, kind, cfg)

    val_prob = _predict_proba(model, X_val)
    threshold = optimal_cost_threshold(
        y_val,
        val_prob,
        false_positive_cost=cfg.false_positive_cost,
        false_negative_cost=cfg.false_negative_cost,
    )
    val_metrics = {
        **compute_metrics(
            y_true=y_val,
            y_prob=val_prob,
            threshold=threshold,
            false_positive_cost=cfg.false_positive_cost,
            false_negative_cost=cfg.false_negative_cost,
        )
    }

    test_metrics: dict[str, Any] = {}
    baseline_test_metrics: dict[str, Any] = {}
    if test_df is not None and len(test_df) > 0:
        X_test = build_features(test_df)
        y_test = test_df[TARGET].to_numpy().astype(int)
        test_metrics = _evaluate(model, X_test, y_test, threshold, cfg)

        baseline = _build_pipeline("logistic", cfg.random_state)
        baseline.fit(X_train, y_train)
        baseline_prob = _predict_proba(baseline, X_test)
        baseline_threshold = optimal_cost_threshold(
            y_val,
            _predict_proba(baseline, X_val),
            false_positive_cost=cfg.false_positive_cost,
            false_negative_cost=cfg.false_negative_cost,
        )
        baseline_test_metrics = compute_metrics(
            y_true=y_test,
            y_prob=baseline_prob,
            threshold=baseline_threshold,
            false_positive_cost=cfg.false_positive_cost,
            false_negative_cost=cfg.false_negative_cost,
        )
        test_metrics["baseline_pr_auc"] = baseline_test_metrics["pr_auc"]
        test_metrics["baseline_roc_auc"] = baseline_test_metrics["roc_auc"]

    metadata: dict[str, Any] = {
        "model_kind": kind,
        "calibrated": bool(cfg.calibrate),
        "threshold": float(threshold),
        "features": ALL_FEATURES,
        "false_positive_cost": cfg.false_positive_cost,
        "false_negative_cost": cfg.false_negative_cost,
        "primary_metric": cfg.primary_metric,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)) if test_df is not None else 0,
        "fraud_rate_train": float(y_train.mean()),
        "training_seconds": float(time.time() - started),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "baseline_test_metrics": baseline_test_metrics,
    }
    result = TrainResult(
        model=model,
        threshold=float(threshold),
        metadata=metadata,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        baseline_test_metrics=baseline_test_metrics,
    )

    if log_to_mlflow:
        _try_log_mlflow(result, cfg)
    return result


def save_model(result: TrainResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": result.model,
            "threshold": result.threshold,
            "metadata": result.metadata,
        },
        path,
    )
    return path


def load_model(path: str | Path) -> dict[str, Any]:
    bundle = joblib.load(path)
    if isinstance(bundle, dict) and "model" in bundle:
        return bundle
    raise ValueError(f"Unrecognized model artifact at {path}")


def write_metadata(result: TrainResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.metadata, indent=2, default=str), encoding="utf-8")
    return path
