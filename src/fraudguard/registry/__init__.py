"""MLflow registry helpers (optional dependency, safe no-ops when absent)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401  # type: ignore
    except Exception:
        return False
    return True


def register_model(
    model_path: str | Path,
    registered_name: str = "fraudguard-champion",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Log a model artifact to MLflow and register it under an alias.

    Returns ``{"registered": bool, "version": str | None, "reason": str}``.
    """
    try:
        import mlflow  # type: ignore
        from mlflow.tracking import MlflowClient  # type: ignore
    except Exception:
        return {
            "registered": False,
            "version": None,
            "reason": "mlflow is not installed",
        }

    try:
        mlflow.set_experiment("fraudguard")
        with mlflow.start_run(run_name="register"):
            info = mlflow.sklearn.log_model(  # type: ignore[attr-defined]
                str(model_path), artifact_path="model"
            )
            result = mlflow.register_model(
                model_uri=f"runs:/{info.run_id}/model",
                name=registered_name,
            )
            client = MlflowClient()
            client.set_registered_model_alias(registered_name, "champion", result.version)
            if metadata:
                for key, value in metadata.items():
                    if isinstance(value, (int, float, str)):
                        client.set_model_version_tag(
                            registered_name, result.version, key, str(value)
                        )
        return {
            "registered": True,
            "version": str(result.version),
            "reason": "ok",
        }
    except Exception as exc:  # pragma: no cover - optional integration
        return {"registered": False, "version": None, "reason": str(exc)}
