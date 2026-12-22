"""Model loading and scoring logic shared by the API and batch scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.data.paysim import RAW_COLUMNS
from fraudguard.explain import explain_transaction
from fraudguard.features.engineering import build_features, TARGET
from fraudguard.training.train import load_model

_TXN_FIELDS = [c for c in RAW_COLUMNS if c != TARGET]


class FraudScorer:
    """Loads a saved artifact bundle and scores transactions."""

    def __init__(
        self,
        model: Any,
        threshold: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.threshold = float(threshold)
        self.metadata = metadata or {}

    @classmethod
    def from_path(cls, path: str | Path) -> "FraudScorer":
        bundle = load_model(path)
        return cls(
            model=bundle["model"],
            threshold=float(bundle["threshold"]),
            metadata=bundle.get("metadata", {}),
        )

    def predict_proba(self, txn: pd.DataFrame) -> np.ndarray:
        X = build_features(txn)
        proba = self.model.predict_proba(X)
        classes = list(getattr(self.model, "classes_", [0, 1]))
        if 1 in classes:
            return np.asarray(proba[:, classes.index(1)], dtype=float)
        return np.zeros(len(X), dtype=float)

    def score_transaction(
        self,
        txn: dict[str, Any],
        explain: bool = False,
        top_k: int = 5,
    ) -> dict[str, Any]:
        frame = pd.DataFrame([{k: txn.get(k) for k in _TXN_FIELDS}])
        score = float(self.predict_proba(frame)[0])
        decision = "fraud" if score >= self.threshold else "legit"
        result: dict[str, Any] = {
            "score": score,
            "decision": decision,
            "threshold": self.threshold,
            "model_trained_at": self.metadata.get("trained_at"),
            "model_kind": self.metadata.get("model_kind"),
        }
        if explain:
            features = build_features(frame)
            result["reasons"] = explain_transaction(self.model, features, top_k=top_k)
        return result

    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df[_TXN_FIELDS].copy()
        scores = self.predict_proba(frame)
        out = df.copy()
        out["score"] = scores
        out["decision"] = np.where(scores >= self.threshold, "fraud", "legit")
        return out
