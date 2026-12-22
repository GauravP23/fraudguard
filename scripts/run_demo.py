#!/usr/bin/env python3
"""End-to-end demo: train champion, inject drift scenarios, monitor, retrain.

Outputs:
    artifacts/demo_report.json          summary across scenarios
    artifacts/demo/<scenario>/drift_report.{json,html}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudguard.config import load_config, resolve_path  # noqa: E402
from fraudguard.data.drift import DriftScenario, inject_drift  # noqa: E402
from fraudguard.data.paysim import load_dataset, temporal_split  # noqa: E402
from fraudguard.orchestration import run_monitoring_cycle  # noqa: E402
from fraudguard.training.train import TrainConfig, save_model, train_model  # noqa: E402


def _split_frame(df, frac: float = 0.6):
    n = len(df)
    cut = int(n * frac)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="FraudGuard drift + retrain demo")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--strength", type=float, default=0.6)
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--no-retrain", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.rows is not None:
        cfg["data"]["n_rows"] = args.rows

    print(f"[1/4] Generating dataset (source={cfg['data']['source']}, n_rows={cfg['data'].get('n_rows')})")
    df = load_dataset(cfg)
    split = temporal_split(
        df,
        train_frac=float(cfg["data"].get("train_frac", 0.70)),
        val_frac=float(cfg["data"].get("val_frac", 0.15)),
    )
    print(
        f"      train={len(split.train):,} val={len(split.val):,} test={len(split.test):,} "
        f"fraud_rate={df['isFraud'].mean():.4%}"
    )

    print("[2/4] Training champion on the historical window")
    train_cfg = TrainConfig.from_config(cfg)
    trained = train_model(split.train, split.val, split.test, cfg=train_cfg)
    model_path = resolve_path(cfg["paths"]["model_path"])
    save_model(trained, model_path)
    _champion_bytes = model_path.read_bytes()  # snapshot for reproducible scenarios
    print(
        f"      champion kind={trained.metadata['model_kind']} threshold={trained.threshold:.4f} "
        f"test_pr_auc={trained.test_metrics['pr_auc']:.4f} "
        f"baseline_pr_auc={trained.baseline_test_metrics['pr_auc']:.4f}"
    )

    # Split the held-out test period into a baseline window and a newer window.
    baseline, recent_raw = _split_frame(split.test, frac=0.5)
    scenario_list = args.scenarios or [
        DriftScenario.NONE.value,
        DriftScenario.COVARIATE_SHIFT.value,
        DriftScenario.CONCEPT_SHIFT.value,
        DriftScenario.LABEL_NOISE.value,
    ]

    print(f"[3/4] Running {len(scenario_list)} drift scenarios (strength={args.strength})")
    summaries = []
    for idx, scenario in enumerate(scenario_list):
        start = time.time()
        drifted_recent = inject_drift(
            recent_raw, scenario=scenario, strength=args.strength, seed=100 + idx
        )
        recent_train, recent_eval = _split_frame(drifted_recent, frac=0.6)

        import pandas as pd

        if scenario == DriftScenario.CONCEPT_SHIFT.value:
            # concept drift: the label rule changed, so weight the newest
            # matured labels much more heavily than the stale history
            retrain_df = pd.concat(
                [
                    split.train.sample(frac=0.15, random_state=42),
                    split.val.sample(frac=0.15, random_state=42),
                    baseline.sample(frac=0.30, random_state=42),
                    recent_train,
                ],
                ignore_index=True,
            )
        else:
            retrain_df = pd.concat(
                [split.train, split.val, baseline, recent_train], ignore_index=True
            )

        report = run_monitoring_cycle(
            reference_df=baseline,
            current_df=recent_eval,
            config_path=args.config,
            output_dir=str(Path("artifacts") / "demo" / scenario),
            retrain_on_drift=not args.no_retrain,
            include_multivariate=True,
            alert=False,
            retrain_df=retrain_df,
        )
        decision = report.get("decision", {})
        challenger = decision.get("challenger_metrics_on_current")
        summary = {
            "scenario": scenario,
            "expected_drift": scenario != DriftScenario.NONE.value,
            "detected": bool(report["drifted"]),
            "overall_severity": report["overall_severity"],
            "drifted_features": report["drifted_features"],
            "drifted_metrics_count": len(report["drifted_metrics"]),
            "champion_pr_auc": report["champion_metrics_on_current"]["pr_auc"],
            "champion_expected_cost": report["champion_metrics_on_current"]["expected_cost"],
            "retrained": bool(decision.get("retrained", False)),
            "promoted": bool(decision.get("promoted", False)),
            "challenger_pr_auc": challenger["pr_auc"] if challenger else None,
            "challenger_expected_cost": (
                challenger["expected_cost"] if challenger else None
            ),
            "reason": decision.get("reason") or (
                decision.get("gate", {}) or {}
            ).get("reason"),
        }
        summaries.append(summary)
        print(
            f"      {scenario:16s} detected={summary['detected']} "
            f"severity={summary['overall_severity']:8s} "
            f"champ_pr_auc={summary['champion_pr_auc']:.4f} "
            f"retrained={summary['retrained']} promoted={summary['promoted']} "
            f"({time.time() - start:.1f}s)"
        )
        # restore the original champion so each scenario starts from the same state
        model_path.write_bytes(_champion_bytes)

    detected_flags = [s["detected"] for s in summaries if s["expected_drift"]]
    false_alarms = [s["detected"] for s in summaries if not s["expected_drift"]]
    validation = {
        "scenarios": len(summaries),
        "detection_recall": (
            sum(detected_flags) / len(detected_flags) if detected_flags else None
        ),
        "false_alarm_rate": (
            sum(false_alarms) / len(false_alarms) if false_alarms else None
        ),
        "promotions": sum(1 for s in summaries if s["promoted"]),
    }

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "strength": args.strength,
        "champion": {
            "model_kind": trained.metadata["model_kind"],
            "threshold": trained.threshold,
            "test_pr_auc": trained.test_metrics["pr_auc"],
            "test_roc_auc": trained.test_metrics["roc_auc"],
            "baseline_pr_auc": trained.baseline_test_metrics["pr_auc"],
            "test_metrics": trained.test_metrics,
            "baseline_test_metrics": trained.baseline_test_metrics,
        },
        "summaries": summaries,
        "validation": validation,
    }
    out_path = resolve_path("artifacts/demo_report.json")
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    print("[4/4] Validation summary")
    print(json.dumps(validation, indent=2))
    print(f"      report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
