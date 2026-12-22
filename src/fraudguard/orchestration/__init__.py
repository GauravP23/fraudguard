"""Scheduled drift monitoring and auto-retraining cycle."""

from __future__ import annotations

import shutil
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.config import load_config, load_policies, resolve_path
from fraudguard.features.engineering import TARGET, build_features
from fraudguard.monitoring.drift_detector import analyze_drift
from fraudguard.reporting import save_json, send_slack_alert, write_html_report
from fraudguard.serving.scorer import FraudScorer
from fraudguard.training.gate import evaluate_promotion
from fraudguard.training.metrics import compute_metrics
from fraudguard.training.train import TrainConfig, save_model, train_model


def run_monitoring_cycle(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    config_path: str = "config/config.yaml",
    policies_path: str | None = None,
    output_dir: str = "artifacts",
    retrain_on_drift: bool = True,
    include_multivariate: bool = True,
    alert: bool = True,
    retrain_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Detect drift on a new window and retrain/promote if needed.

    ``reference_df`` is the labelled baseline window used for drift comparison;
    ``current_df`` is the new labelled window used for both drift detection and
    champion/challenger evaluation. ``retrain_df`` (optional) is the matured
    historical + recent labelled data used to fit the challenger; it defaults
    to ``reference_df``. In production labels may lag, so callers pass only
    matured labels to these frames.
    """
    cfg = load_config(config_path)
    policies = load_policies(
        policies_path or cfg.get("paths", {}).get("drift_policies", "config/drift_policies.yaml")
    )
    model_path = resolve_path(cfg["paths"]["model_path"])
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scorer = FraudScorer.from_path(model_path)
    ref_features = build_features(reference_df)
    cur_features = build_features(current_df)

    ref_scores = scorer.predict_proba(reference_df)
    cur_scores = scorer.predict_proba(current_df)

    y_ref = reference_df[TARGET].to_numpy().astype(int)
    y_cur = current_df[TARGET].to_numpy().astype(int)

    ref_metrics = compute_metrics(
        y_ref,
        ref_scores,
        threshold=scorer.threshold,
        false_positive_cost=scorer.metadata.get("false_positive_cost", 5.0),
        false_negative_cost=scorer.metadata.get("false_negative_cost", 500.0),
    )
    cur_metrics = compute_metrics(
        y_cur,
        cur_scores,
        threshold=scorer.threshold,
        false_positive_cost=scorer.metadata.get("false_positive_cost", 5.0),
        false_negative_cost=scorer.metadata.get("false_negative_cost", 500.0),
    )

    report = analyze_drift(
        ref_features,
        cur_features,
        policies,
        reference_scores=ref_scores,
        current_scores=cur_scores,
        baseline_metrics=ref_metrics,
        current_metrics=cur_metrics,
        include_multivariate=include_multivariate,
    )
    report["champion_metrics_on_reference"] = ref_metrics
    report["champion_metrics_on_current"] = cur_metrics

    decision: dict[str, Any] = {
        "retrained": False,
        "promoted": False,
        "reason": "no drift detected",
    }

    if retrain_on_drift and report["drifted"]:
        train_cfg = TrainConfig.from_config(cfg)
        candidate_train = retrain_df if retrain_df is not None else reference_df
        result = train_model(candidate_train, cfg=train_cfg)
        X_cur = build_features(current_df)
        # score challenger on the current window
        proba = result.model.predict_proba(X_cur)
        classes = list(getattr(result.model, "classes_", [0, 1]))
        chall_prob = (
            np.asarray(proba[:, classes.index(1)], dtype=float)
            if 1 in classes
            else np.zeros(len(X_cur))
        )
        challenger_metrics = compute_metrics(
            y_cur,
            chall_prob,
            threshold=result.threshold,
            false_positive_cost=train_cfg.false_positive_cost,
            false_negative_cost=train_cfg.false_negative_cost,
        )
        # Business objective is expected cost (lower is better), but never
        # promote a model whose ranking quality materially regressed.
        floors: dict[str, float] = {}
        champ_pr_auc = cur_metrics.get("pr_auc")
        if champ_pr_auc is not None and np.isfinite(float(champ_pr_auc)):
            floors["pr_auc"] = 0.95 * float(champ_pr_auc)
        gate = evaluate_promotion(
            champion_metrics=cur_metrics,
            challenger_metrics=challenger_metrics,
            primary_metric="expected_cost",
            min_delta=0.0,
            floor_metrics=floors,
            lower_is_better=True,
        )
        decision = {
            "retrained": True,
            "promoted": bool(gate["promote"]),
            "gate": gate,
            "challenger_metrics_on_current": challenger_metrics,
            "candidate_threshold": result.threshold,
        }
        report["drift_detected_before_retrain"] = True
        report["decision"] = decision

        if gate["promote"]:
            backup = model_path.with_suffix(".champion.joblib")
            shutil.copy2(model_path, backup)
            save_model(result, model_path)
            decision["backup_path"] = str(backup)
            decision["new_model_trained_at"] = result.metadata.get("trained_at")

    report["decision"] = decision

    json_path = save_json(report, out_dir / "drift_report.json")
    html_path = write_html_report(report, out_dir / "drift_report.html")
    report["artifacts"] = {"json": str(json_path), "html": str(html_path)}

    if alert:
        report["alert_sent"] = send_slack_alert(report)
    return report
