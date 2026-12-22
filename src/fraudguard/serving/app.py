"""FastAPI scoring service.

Run locally after training:
    uvicorn fraudguard.serving.app:app --reload --port 8000
"""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from fraudguard.config import resolve_path
from fraudguard.serving.schemas import (
    BatchScoreRequest,
    HealthResponse,
    ScoreResponse,
    Transaction,
)
from fraudguard.serving.scorer import FraudScorer

app = FastAPI(
    title="FraudGuard Scoring API",
    version="0.1.0",
    description="Real-time transaction fraud scoring with explanations.",
)

_MODEL_PATH = Path(
    os.environ.get("FRAUDGUARD_MODEL_PATH", "artifacts/model.joblib")
)
_scorer: FraudScorer | None = None
_score_log: deque[dict[str, Any]] = deque(maxlen=1000)


def _model_file() -> Path:
    path = _MODEL_PATH
    return path if path.is_absolute() else resolve_path(path)


def get_scorer() -> FraudScorer:
    """Lazily load the model artifact; reload if it changed on disk."""
    global _scorer
    path = _model_file()
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model artifact not found at {path}. "
                "Train one first with `python scripts/train.py`."
            ),
        )
    if _scorer is None or getattr(_scorer, "_loaded_mtime", None) != path.stat().st_mtime:
        scorer = FraudScorer.from_path(path)
        scorer._loaded_mtime = path.stat().st_mtime  # type: ignore[attr-defined]
        _scorer = scorer
    return _scorer


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    path = _model_file()
    return HealthResponse(
        status="ok",
        model_loaded=path.exists(),
        model_path=str(path),
    )


@app.get("/model")
def model_info() -> dict[str, Any]:
    scorer = get_scorer()
    return {
        "threshold": scorer.threshold,
        "metadata": scorer.metadata,
    }


@app.post("/score", response_model=ScoreResponse)
def score(txn: Transaction) -> dict[str, Any]:
    scorer = get_scorer()
    result = scorer.score_transaction(txn.model_dump(), explain=False)
    _score_log.append({"ts": result.get("model_trained_at"), **result})
    return result


@app.post("/explain", response_model=ScoreResponse)
def explain(txn: Transaction, top_k: int = 5) -> dict[str, Any]:
    scorer = get_scorer()
    return scorer.score_transaction(txn.model_dump(), explain=True, top_k=top_k)


@app.post("/score/batch")
def score_batch(request: BatchScoreRequest) -> dict[str, Any]:
    import pandas as pd

    scorer = get_scorer()
    frame = pd.DataFrame([t.model_dump() for t in request.transactions])
    scored = scorer.score_batch(frame)
    records = scored[
        ["score", "decision"]
    ].to_dict(orient="records")
    return {"predictions": records, "count": len(records)}


@app.get("/scores/recent")
def recent_scores(limit: int = 50) -> dict[str, Any]:
    return {"scores": list(_score_log)[-limit:]}
