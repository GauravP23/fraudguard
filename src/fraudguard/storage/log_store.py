"""SQLite-backed prediction and delayed-label log.

Stores every scored transaction (raw features, score, decision, model version)
and supports recording ground-truth labels that arrive later. The schema is
deliberately simple so it can be swapped for PostgreSQL in production.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from fraudguard.data.paysim import RAW_COLUMNS

_PREDICTION_FEATURE_COLUMNS = [c for c in RAW_COLUMNS if c != "isFraud"]


class PredictionLogStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    ts TEXT NOT NULL,
                    model_version TEXT,
                    features TEXT NOT NULL,
                    score REAL NOT NULL,
                    decision TEXT NOT NULL,
                    threshold REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS labels (
                    prediction_id TEXT PRIMARY KEY,
                    actual INTEGER NOT NULL CHECK (actual IN (0, 1)),
                    labeled_at TEXT NOT NULL,
                    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id)
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions(ts);
                """
            )

    def log_prediction(
        self,
        prediction_id: str | None,
        ts: str,
        model_version: str,
        features: dict[str, Any],
        score: float,
        decision: str,
        threshold: float,
    ) -> str:
        pid = prediction_id or str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO predictions
                    (prediction_id, ts, model_version, features, score, decision, threshold)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    ts,
                    model_version,
                    json.dumps(features, default=str),
                    float(score),
                    decision,
                    float(threshold),
                ),
            )
        return pid

    def log_label(
        self,
        prediction_id: str,
        actual: int,
        labeled_at: str | None = None,
    ) -> dict[str, Any]:
        if int(actual) not in (0, 1):
            raise ValueError("actual must be 0 or 1")
        ts = labeled_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM predictions WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(prediction_id)
            conn.execute(
                """
                INSERT OR REPLACE INTO labels (prediction_id, actual, labeled_at)
                VALUES (?, ?, ?)
                """,
                (prediction_id, int(actual), ts),
            )
        return {"prediction_id": prediction_id, "actual": int(actual), "labeled_at": ts}

    def count_predictions(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()
        return int(row["n"])

    def count_labels(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM labels").fetchone()
        return int(row["n"])

    def fetch_labelled_window(self, limit: int = 5000) -> pd.DataFrame:
        """Return the most recent labelled predictions as a raw-feature frame.

        The result has the raw PaySim feature columns plus ``isFraud`` (from the
        delayed label), ``score``, ``decision``, ``prediction_id`` and ``ts`` so
        it can be passed straight into the drift/monitoring cycle.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.prediction_id, p.ts, p.features, p.score, p.decision,
                       p.threshold, l.actual
                FROM predictions p
                JOIN labels l ON l.prediction_id = p.prediction_id
                ORDER BY p.ts DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

        if not rows:
            return pd.DataFrame(
                columns=[*_PREDICTION_FEATURE_COLUMNS, "isFraud", "score", "decision"]
            )

        records = []
        for row in reversed(rows):  # chronological order
            feat = json.loads(row["features"])
            record = {col: feat.get(col) for col in _PREDICTION_FEATURE_COLUMNS}
            record["isFraud"] = int(row["actual"])
            record["score"] = float(row["score"])
            record["decision"] = row["decision"]
            record["prediction_id"] = row["prediction_id"]
            record["ts"] = row["ts"]
            records.append(record)
        return pd.DataFrame.from_records(records)
