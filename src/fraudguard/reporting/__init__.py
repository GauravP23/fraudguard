"""Drift report persistence and alerting."""

from __future__ import annotations

import json
import os
import urllib.request
from html import escape
from pathlib import Path
from typing import Any


def save_json(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def render_html(report: dict[str, Any]) -> str:
    rows = []
    for r in report.get("results", []):
        color = {"ok": "#2e7d32", "warn": "#ed6c02", "critical": "#c62828"}.get(
            r.get("severity", "ok"), "#555"
        )
        rows.append(
            "<tr>"
            f"<td>{escape(str(r.get('kind', '')))}</td>"
            f"<td>{escape(str(r.get('feature', '')))}</td>"
            f"<td>{escape(str(r.get('metric', '')))}</td>"
            f"<td>{r.get('value', 0):.4f}</td>"
            f"<td style='color:{color};font-weight:600'>"
            f"{escape(str(r.get('severity', '')))}</td>"
            "</tr>"
        )
    overall = escape(str(report.get("overall_severity", "ok")))
    generated = escape(str(report.get("generated_at", "")))
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>FraudGuard Drift Report</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #222; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; font-size: 13px; }}
th {{ background: #f5f5f5; }}
</style></head><body>
<h1>FraudGuard Drift Report</h1>
<p><strong>Generated:</strong> {generated}</p>
<p><strong>Overall severity:</strong> {overall}</p>
<p><strong>Drifted features:</strong> {escape(', '.join(report.get('drifted_features', [])) or 'none')}</p>
<table>
<thead><tr><th>Kind</th><th>Feature</th><th>Metric</th><th>Value</th><th>Severity</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
</body></html>"""


def write_html_report(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report), encoding="utf-8")
    return path


def send_slack_alert(
    report: dict[str, Any],
    webhook_url: str | None = None,
    timeout: int = 5,
) -> bool:
    """Post a compact drift alert to Slack. Returns True if delivered."""
    url = webhook_url or os.environ.get("SLACK_WEBHOOK_URL")
    if not url or report.get("overall_severity", "ok") == "ok":
        return False

    text = (
        f"FraudGuard drift alert: severity={report.get('overall_severity')} | "
        f"drifted_features={', '.join(report.get('drifted_features', [])) or 'multivariate'}"
    )
    payload = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False
