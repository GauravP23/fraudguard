#!/usr/bin/env python3
"""Train the FraudGuard champion model and persist artifacts.

Usage:
    python scripts/train.py            # synthetic data (offline)
    python scripts/train.py --mlflow   # also log to MLflow if installed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudguard.config import load_config, resolve_path  # noqa: E402
from fraudguard.data.paysim import load_dataset, temporal_split  # noqa: E402
from fraudguard.training.train import (  # noqa: E402
    TrainConfig,
    save_model,
    train_model,
    write_metadata,
)


def _print_metrics(name: str, metrics: dict) -> None:
    keys = ["pr_auc", "roc_auc", "recall", "precision", "f1", "expected_cost", "brier"]
    parts = [f"{k}={metrics[k]:.4f}" if isinstance(metrics.get(k), float) else f"{k}={metrics.get(k)}" for k in keys if k in metrics]
    print(f"  {name}: " + " | ".join(parts))


def main() -> int:
    parser = argparse.ArgumentParser(description="Train FraudGuard model")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--rows", type=int, default=None, help="override synthetic row count")
    parser.add_argument("--mlflow", action="store_true", help="log run to MLflow if installed")
    parser.add_argument("--no-calibrate", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.rows is not None:
        cfg["data"]["n_rows"] = args.rows

    print(f"[1/4] Loading dataset (source={cfg['data']['source']}, n_rows={cfg['data'].get('n_rows')})")
    df = load_dataset(cfg)
    print(f"      rows={len(df):,}  fraud_rate={df['isFraud'].mean():.4%}")

    print("[2/4] Temporal split (70/15/15, no shuffling)")
    split = temporal_split(
        df,
        train_frac=float(cfg["data"].get("train_frac", 0.70)),
        val_frac=float(cfg["data"].get("val_frac", 0.15)),
    )
    print(
        f"      train={len(split.train):,}  val={len(split.val):,}  test={len(split.test):,}"
    )

    train_cfg = TrainConfig.from_config(cfg)
    if args.no_calibrate:
        train_cfg.calibrate = False

    print("[3/4] Training candidate + baseline, tuning cost-based threshold")
    result = train_model(
        split.train,
        split.val,
        split.test,
        cfg=train_cfg,
        log_to_mlflow=args.mlflow,
    )

    print(f"[4/4] Saving artifacts (model_kind={result.metadata['model_kind']}, threshold={result.threshold:.4f})")
    model_path = resolve_path(cfg["paths"]["model_path"])
    meta_path = resolve_path(cfg["paths"]["metadata_path"])
    save_model(result, model_path)
    write_metadata(result, meta_path)
    print(f"      model -> {model_path}")
    print(f"      metadata -> {meta_path}")

    print("\nMetrics")
    _print_metrics("val      ", result.val_metrics)
    _print_metrics("test     ", result.test_metrics)
    _print_metrics("baseline ", result.baseline_test_metrics)
    if result.test_metrics and result.baseline_test_metrics:
        delta = result.test_metrics["pr_auc"] - result.baseline_test_metrics["pr_auc"]
        print(f"  PR-AUC lift vs logistic baseline: {delta:+.4f}")
    print("\nTest metrics JSON:")
    print(json.dumps(result.test_metrics, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
