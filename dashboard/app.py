"""Streamlit dashboard for FraudGuard.

Run after training/demo:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fraudguard.serving.scorer import FraudScorer  # noqa: E402

ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="FraudGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ FraudGuard — Fraud Detection & Drift Monitoring")


def _load_json(name: str) -> dict | None:
    path = ARTIFACTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def _load_scorer(model_path: str) -> FraudScorer | None:
    try:
        return FraudScorer.from_path(model_path)
    except Exception:
        return None


demo = _load_json("demo_report.json")
metadata = _load_json("model_metadata.json")
drift = _load_json("drift_report.json")

if demo is None and metadata is None:
    st.warning(
        "No artifacts found yet. Run `python scripts/train.py` and "
        "`python scripts/run_demo.py` first."
    )
    st.stop()

tab_overview, tab_drift, tab_score, tab_reports = st.tabs(
    ["Overview", "Drift scenarios", "Live scoring", "Reports"]
)

with tab_overview:
    st.subheader("Champion model")
    if demo:
        champ = demo["champion"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test PR-AUC", f"{champ['test_pr_auc']:.3f}")
        c2.metric(
            "PR-AUC lift vs baseline",
            f"{champ['test_pr_auc'] - champ['baseline_pr_auc']:+.3f}",
        )
        tm = champ["test_metrics"]
        c3.metric("Recall @ 1% FPR", f"{tm.get('recall_at_1pct_fpr', 0):.3f}")
        c4.metric("Expected cost (test)", f"{tm.get('expected_cost', 0):,.0f}")
        st.caption(
            f"model_kind={champ['model_kind']} · threshold={champ['threshold']:.4f} · "
            f"fraud_rate_train={metadata.get('fraud_rate_train', 0):.4%}"
            if metadata
            else ""
        )
        st.markdown("#### Test metrics vs logistic baseline")
        keys = ["pr_auc", "roc_auc", "recall", "precision", "f1", "brier", "expected_cost"]
        comparison = pd.DataFrame(
            {
                "candidate": [tm.get(k) for k in keys],
                "logistic_baseline": [champ["baseline_test_metrics"].get(k) for k in keys],
            },
            index=keys,
        )
        st.dataframe(comparison.style.format("{:.4f}"), use_container_width=True)
    elif metadata:
        st.json(metadata)

with tab_drift:
    st.subheader("Injected drift scenario validation")
    if demo:
        v = demo["validation"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Detection recall", f"{v['detection_recall']:.0%}" if v["detection_recall"] is not None else "n/a")
        c2.metric("False-alarm rate", f"{v['false_alarm_rate']:.0%}" if v["false_alarm_rate"] is not None else "n/a")
        c3.metric("Auto-promotions", str(v["promotions"]))
        c4.metric("Scenarios", str(v["scenarios"]))

        rows = []
        for s in demo["summaries"]:
            rows.append(
                {
                    "scenario": s["scenario"],
                    "drift detected": s["detected"],
                    "severity": s["overall_severity"],
                    "champion PR-AUC": s["champion_pr_auc"],
                    "champion cost": s["champion_expected_cost"],
                    "retrained": s["retrained"],
                    "promoted": s["promoted"],
                    "challenger cost": s["challenger_expected_cost"],
                    "reason": s["reason"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.bar_chart(
            pd.DataFrame(
                {
                    "champion": [s["champion_expected_cost"] for s in demo["summaries"]],
                    "challenger": [
                        s["challenger_expected_cost"] or 0 for s in demo["summaries"]
                    ],
                },
                index=[s["scenario"] for s in demo["summaries"]],
            )
        )
    else:
        st.info("Run `python scripts/run_demo.py` to generate scenario results.")

with tab_score:
    st.subheader("Score a transaction")
    model_path = ARTIFACTS / "model.joblib"
    scorer = _load_scorer(str(model_path)) if model_path.exists() else None
    if scorer is None:
        st.info("Train a model first: `python scripts/train.py`.")
    else:
        with st.form("score_form"):
            col1, col2, col3 = st.columns(3)
            txn_type = col1.selectbox(
                "type", ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN"]
            )
            step = col1.number_input("step", min_value=1, value=120)
            amount = col2.number_input("amount", min_value=0.0, value=4500.0)
            old_org = col2.number_input("oldbalanceOrg", min_value=0.0, value=4600.0)
            new_org = col3.number_input("newbalanceOrig", min_value=0.0, value=0.0)
            old_dest = col2.number_input("oldbalanceDest", min_value=0.0, value=200.0)
            new_dest = col3.number_input("newbalanceDest", min_value=0.0, value=4700.0)
            name_orig = col1.text_input("nameOrig", value="C0001234")
            name_dest = col3.text_input("nameDest", value="M0000123")
            submitted = st.form_submit_button("Score")

        if submitted:
            txn = {
                "step": int(step),
                "type": txn_type,
                "amount": float(amount),
                "nameOrig": name_orig,
                "oldbalanceOrg": float(old_org),
                "newbalanceOrig": float(new_org),
                "nameDest": name_dest,
                "oldbalanceDest": float(old_dest),
                "newbalanceDest": float(new_dest),
            }
            result = scorer.score_transaction(txn, explain=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Fraud probability", f"{result['score']:.4f}")
            c2.metric("Decision", result["decision"].upper())
            c3.metric("Threshold", f"{result['threshold']:.4f}")
            reasons = result.get("reasons") or []
            if reasons:
                st.markdown("#### Top contributing features")
                st.dataframe(pd.DataFrame(reasons), hide_index=True)

with tab_reports:
    html_path = ARTIFACTS / "drift_report.html"
    if html_path.exists():
        components.html(html_path.read_text(encoding="utf-8"), height=600, scrolling=True)
    elif drift is not None:
        st.json(drift)
    else:
        st.info("Run the demo to generate drift reports.")
