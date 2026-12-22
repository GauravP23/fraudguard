import pytest

from fraudguard.data.paysim import generate_synthetic_paysim, temporal_split
from fraudguard.features.engineering import TARGET
from fraudguard.serving.scorer import FraudScorer
from fraudguard.training.train import TrainConfig, load_model, save_model, train_model


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    df = generate_synthetic_paysim(n_rows=5000, fraud_rate=0.04, seed=21)
    split = temporal_split(df, 0.7, 0.15)
    cfg = TrainConfig(model_kind="sklearn", calibrate=False, random_state=42)
    result = train_model(split.train, split.val, split.test, cfg=cfg)
    path = tmp_path_factory.mktemp("artifacts") / "model.joblib"
    save_model(result, path)
    return result, path, split


def test_training_produces_usable_model(trained):
    result, path, split = trained
    assert result.metadata["model_kind"] == "sklearn"
    assert 0.0 <= result.threshold <= 1.0
    assert result.test_metrics["pr_auc"] > 0.5
    assert result.val_metrics["roc_auc"] > 0.7
    assert path.exists()
    bundle = load_model(path)
    assert "model" in bundle and "threshold" in bundle


def test_scorer_scores_single_and_batch(trained):
    _, path, split = trained
    scorer = FraudScorer.from_path(path)
    row = split.test.iloc[0].to_dict()
    out = scorer.score_transaction(row, explain=True)
    assert 0.0 <= out["score"] <= 1.0
    assert out["decision"] in {"fraud", "legit"}
    assert "reasons" in out

    batch = scorer.score_batch(split.test.head(25))
    assert {"score", "decision"}.issubset(batch.columns)
    assert len(batch) == 25
    assert batch["score"].between(0, 1).all()


def test_serving_api_health_and_score(trained, monkeypatch):
    from fastapi.testclient import TestClient

    _, path, split = trained
    monkeypatch.setenv("FRAUDGUARD_MODEL_PATH", str(path))
    monkeypatch.setenv("FRAUDGUARD_DB_PATH", str(path.parent / "serving.db"))

    from fraudguard.serving import app as app_module

    app_module._scorer = None
    app_module._MODEL_PATH = path
    client = TestClient(app_module.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    row = split.test.iloc[0]
    payload = {
        "step": int(row["step"]),
        "type": row["type"],
        "amount": float(row["amount"]),
        "nameOrig": row["nameOrig"],
        "oldbalanceOrg": float(row["oldbalanceOrg"]),
        "newbalanceOrig": float(row["newbalanceOrig"]),
        "nameDest": row["nameDest"],
        "oldbalanceDest": float(row["oldbalanceDest"]),
        "newbalanceDest": float(row["newbalanceDest"]),
    }
    resp = client.post("/score", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["score"] <= 1.0
    assert body["decision"] in {"fraud", "legit"}

    explain = client.post("/explain", json=payload)
    assert explain.status_code == 200
    assert isinstance(explain.json()["reasons"], list)

    # prediction was persisted; record a delayed label for it
    prediction_id = body["prediction_id"]
    assert prediction_id
    stats = client.get("/log/stats").json()
    assert stats["predictions"] >= 1

    label_resp = client.post(
        "/labels", json={"prediction_id": prediction_id, "actual": 1}
    )
    assert label_resp.status_code == 200
    assert label_resp.json()["actual"] == 1
    assert client.get("/log/stats").json()["labels"] >= 1

    missing = client.post(
        "/labels", json={"prediction_id": "does-not-exist", "actual": 0}
    )
    assert missing.status_code == 404


def test_training_rejects_single_class():
    df = generate_synthetic_paysim(n_rows=50, fraud_rate=0.0, seed=1)
    df[TARGET] = 0
    with pytest.raises(ValueError):
        train_model(df, cfg=TrainConfig(calibrate=False))
