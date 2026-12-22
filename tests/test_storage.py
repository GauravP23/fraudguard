import pytest

from fraudguard.data.paysim import generate_synthetic_paysim
from fraudguard.features.engineering import TARGET
from fraudguard.storage import PredictionLogStore


def _txn(row) -> dict:
    return {
        "step": int(row["step"]),
        "type": str(row["type"]),
        "amount": float(row["amount"]),
        "nameOrig": str(row["nameOrig"]),
        "oldbalanceOrg": float(row["oldbalanceOrg"]),
        "newbalanceOrig": float(row["newbalanceOrig"]),
        "nameDest": str(row["nameDest"]),
        "oldbalanceDest": float(row["oldbalanceDest"]),
        "newbalanceDest": float(row["newbalanceDest"]),
    }


def test_empty_store_returns_empty_window(tmp_path):
    store = PredictionLogStore(tmp_path / "log.db")
    window = store.fetch_labelled_window()
    assert window.empty
    assert TARGET in window.columns
    assert store.count_predictions() == 0
    assert store.count_labels() == 0


def test_log_prediction_then_label_roundtrip(tmp_path):
    df = generate_synthetic_paysim(n_rows=10, fraud_rate=0.2, seed=5)
    store = PredictionLogStore(tmp_path / "log.db")

    for i, (_, row) in enumerate(df.iterrows()):
        store.log_prediction(
            prediction_id=f"p{i}",
            ts=f"2026-01-01T00:00:{i:02d}+00:00",
            model_version="m1",
            features=_txn(row),
            score=0.1 * i,
            decision="fraud" if i % 2 else "legit",
            threshold=0.3,
        )
    assert store.count_predictions() == 10
    # no labels yet -> empty labelled window
    assert store.fetch_labelled_window().empty

    for i in range(4):
        result = store.log_label(f"p{i}", actual=i % 2)
        assert result["actual"] == i % 2
        assert result["prediction_id"] == f"p{i}"

    window = store.fetch_labelled_window()
    assert len(window) == 4
    assert list(window["prediction_id"]) == ["p0", "p1", "p2", "p3"]
    assert list(window[TARGET]) == [0, 1, 0, 1]
    assert {"step", "type", "amount", "score", "decision"}.issubset(window.columns)
    assert window["amount"].notna().all()
    # labels are idempotent (upsert)
    store.log_label("p0", actual=1)
    assert store.count_labels() == 4
    assert store.fetch_labelled_window().loc[0, TARGET] == 1


def test_label_validation(tmp_path):
    store = PredictionLogStore(tmp_path / "log.db")
    with pytest.raises(KeyError):
        store.log_label("missing", 1)
    with pytest.raises(ValueError):
        store.log_label("missing", 2)
