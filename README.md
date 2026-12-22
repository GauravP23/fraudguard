# 🛡️ FraudGuard — Real-Time Fraud Detection & Drift Monitoring Pipeline

An end-to-end AI/ML system that scores financial transactions for fraud, explains
each decision, monitors feature/prediction/performance drift, and retrains itself
only when a challenger model genuinely beats the champion.

Built with **Python, scikit-learn (LightGBM-ready), FastAPI, MLflow (optional),
Streamlit, Docker, pytest, GitHub Actions**.

---

## What this project demonstrates

- **Leakage-safe ML**: chronological train/val/test split, row-local online-safe
  features, class-imbalance handling (`class_weight="balanced"`), probability
  calibration, cost-based threshold optimization.
- **Evaluation depth**: PR-AUC, ROC-AUC, recall @ 1% FPR, precision/recall/F1,
  Brier score, expected business cost (FP cost vs FN cost).
- **Drift detection**: PSI, KS, Wasserstein, Chi-square, prediction-score PSI,
  a multivariate domain-classifier check, and rolling performance-decay checks,
  all driven by a YAML policy with `warn` / `critical` thresholds.
- **Auto-retraining with safety**: drift triggers a challenger; a
  champion/challenger gate promotes only if expected cost improves while
  ranking quality (PR-AUC) does not materially regress; the previous model is
  backed up for rollback.
- **Validated detector**: controlled drift scenarios (none / covariate /
  concept / label-noise) measure detection recall, false-alarm rate, and
  retraining outcomes.
- **Serving + UI**: FastAPI `/score`, `/explain`, `/score/batch`; Streamlit
  dashboard for model metrics, scenario validation, drift reports, and live
  scoring with feature attributions.
- **Prediction + delayed-label log**: every scored transaction is persisted to
  SQLite (`artifacts/fraudguard.db`) with its raw features and model version;
  `POST /labels` records ground truth when it arrives and
  `fetch_labelled_window()` returns a ready-to-monitor window joined from the
  log.
- **Engineering hygiene**: 23 unit/integration tests, deterministic synthetic
  fallback, optional dependencies with sklearn fallbacks, CI workflow, Docker.

### Implemented vs. roadmap

| Area | Status |
|---|---|
| Training, calibration, cost-based threshold, evaluation | ✅ Implemented |
| FastAPI scoring + explanations (SHAP if installed, importance fallback) | ✅ Implemented |
| Prediction + delayed-label log (SQLite) + `/labels` endpoint + window loader | ✅ Implemented |
| Drift engine + policy YAML + HTML/JSON reports + Slack webhook | ✅ Implemented |
| Monitoring cycle: detect → retrain → gate → promote/backup | ✅ Implemented |
| Drift-scenario validation harness + Streamlit dashboard | ✅ Implemented |
| MLflow logging/registry helpers | ✅ Implemented (optional dep) |
| Redis online feature store, PostgreSQL migration of the log, Kafka replay, Prefect scheduler | 🔜 Roadmap (local cycle is a plain Python function, easy to wrap) |
| Real PaySim dataset | ✅ Loader included; synthetic fallback used offline |

---

## Architecture

```
                    ┌──────────────────────────────┐
                    │  Transaction stream / replay │
                    └──────────────┬───────────────┘
                                   ▼
                      ┌─────────────────────────┐
                      │  Feature engineering    │  row-local features only
                      │  (train/serve identical)│
                      └───────┬─────────┬───────┘
                              │         │
              ┌───────────────▼──┐   ┌──▼─────────────────┐
              │ Training pipeline│   │  FastAPI /score    │
              │ HistGB/LightGBM  │   │  /explain /batch   │
              │ calibration      │   └──┬─────────────────┘
              │ cost threshold   │      │ prediction logs (roadmap: Postgres)
              └───────┬──────────┘      ▼
                      │        ┌────────────────────────┐
                      ▼        │  New labelled window   │
              ┌────────────────┴───────┐                │
              │  Drift engine          │◄───────────────┘
              │  PSI · KS · Wasserstein│
              │  Chi² · score PSI      │
              │  domain classifier AUC │
              │  performance decay     │
              └───────┬────────────────┘
                      │ drift detected?
                      ▼
              ┌────────────────────────┐    promote (cost ↓, PR-AUC floor)
              │  Retrain challenger    │───────────────► MLflow / model.joblib
              │  + champion/challenger │    backup previous champion
              │  gate                  │
              └───────┬────────────────┘
                      ▼
              JSON/HTML report · Slack alert · Streamlit dashboard
```

---

## Measured results

Synthetic PaySim-style dataset, 60,000 rows, 1.66% fraud, seed 42, temporal split
42k / 9k / 9k. Candidate: calibrated `HistGradientBoostingClassifier` (the
LightGBM fallback when `lightgbm` is not installed).

### Champion vs. baseline (held-out test set)

| Metric | Candidate | Logistic baseline |
|---|---|---|
| PR-AUC | **0.774** | 0.145 |
| ROC-AUC | **0.936** | 0.855 |
| Recall @ 1% FPR | **0.868** | — |
| Precision / Recall / F1 | 0.559 / 0.868 / 0.680 | 0.089 / 0.888 / 0.162 |
| Brier score | **0.0068** | 0.1336 |
| Expected cost (FN=500, FP=5) | **10,520** | 15,380 |

Threshold is chosen on validation by minimizing expected cost (0.0309 in this run).

### Drift-scenario validation (strength 0.6)

| Scenario | Drift detected | Severity | Champion PR-AUC | Champion cost | Retrained | Promoted | Challenger cost |
|---|---|---|---|---|---|---|---|
| none (control) | No | ok | 0.865 | 130 | No | No | — |
| covariate_shift | Yes | critical | 0.690 | 1,970 | Yes | No | 2,720 |
| concept_shift | Yes | critical | 0.202 | 42,170 | Yes | **Yes** | **23,185** |
| label_noise | Yes | critical | 0.248 | 47,630 | Yes | No | 47,735 |

- **Detection recall: 100%** (3/3 drift scenarios caught)
- **False-alarm rate: 0%** on the drift-free control window
- The gate **promoted** the concept-shift challenger (expected cost −45%) and
  **refused** promotion for covariate shift and label noise, protecting the
  champion.

Reproduce with `python scripts/run_demo.py` (about 30s). Outputs land in
`artifacts/demo_report.json` and `artifacts/demo/<scenario>/drift_report.{json,html}`.

---

## Quickstart

```bash
cd fraudguard
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,serve,dashboard]"

# 1. Train + save artifacts/model.joblib and metadata
python scripts/train.py            # add --mlflow if MLflow is installed/configured
# or: make train

# 2. Run the end-to-end drift → retrain → gate demo
python scripts/run_demo.py         # or: make demo

# 3. Tests
pytest                             # or: make test

# 4. API
uvicorn fraudguard.serving.app:app --reload --port 8000
# or: make serve

# 5. Dashboard
streamlit run dashboard/app.py     # or: make dashboard
```

> If `pip install -e .` is skipped, prefix commands with `PYTHONPATH=src`
> (the `Makefile` already does this).

### Using the real PaySim dataset

1. Download `PS_20174392719_1491204439457_log.csv` from Kaggle and save it as
   `data/paysim.csv`.
2. Set `data.source: paysim` in `config/config.yaml`.
3. Re-run training/demo. The loader normalises columns and enforces chronological
   ordering.

### Docker

```bash
make train && make demo            # artifacts/ must exist for the containers
docker compose up --build          # api :8000, dashboard :8501
docker compose --profile mlops up mlflow   # optional MLflow UI :5000
```

---

## API examples

```bash
curl -s localhost:8000/health

curl -s -X POST localhost:8000/explain \
  -H 'Content-Type: application/json' \
  -d '{
    "step": 120, "type": "TRANSFER", "amount": 4500.0,
    "nameOrig": "C0001234", "oldbalanceOrg": 4600.0, "newbalanceOrig": 0.0,
    "nameDest": "M0000123", "oldbalanceDest": 200.0, "newbalanceDest": 4700.0
  }'
```

Response: `score`, `decision`, `threshold`, and `reasons` (top feature
attributions — SHAP when installed, otherwise model importance).

Endpoints: `GET /health`, `GET /model`, `POST /score`, `POST /explain`,
`POST /score/batch`, `POST /labels`, `GET /log/stats`, `GET /scores/recent`.

Every `/score` and `/score/batch` call returns a `prediction_id` and persists
the transaction + score to the SQLite log. When the ground-truth outcome is
known later:

```bash
curl -s -X POST localhost:8000/labels \
  -H 'Content-Type: application/json' \
  -d '{"prediction_id": "<id from /score>", "actual": 1}'

curl -s localhost:8000/log/stats
```

`PredictionLogStore.fetch_labelled_window()` joins the two tables and returns a
raw-feature frame ready for `analyze_drift` / `run_monitoring_cycle`.

---

## Project layout

```
fraudguard/
├── config/
│   ├── config.yaml            # data source, model, cost ratios, paths
│   └── drift_policies.yaml    # warn/critical thresholds per metric
├── src/fraudguard/
│   ├── config.py
│   ├── data/
│   │   ├── paysim.py          # real loader, synthetic generator, temporal split
│   │   └── drift.py           # covariate / concept / label-noise injection
│   ├── features/engineering.py
│   ├── training/
│   │   ├── metrics.py         # PR-AUC, recall@FPR, Brier, expected cost
│   │   ├── threshold.py       # cost-minimizing threshold
│   │   ├── train.py           # candidate + baseline, calibration, artifact
│   │   └── gate.py            # champion/challenger promotion gate
│   ├── monitoring/
│   │   ├── stats.py           # PSI, KS, Chi², Wasserstein
│   │   ├── domain_classifier.py
│   │   └── drift_detector.py  # feature/prediction/performance report
│   ├── explain/               # SHAP wrapper + importance fallback
│   ├── serving/               # scorer.py, schemas.py, FastAPI app.py
│   ├── storage/               # SQLite prediction + delayed-label log
│   ├── orchestration/         # monitoring cycle (detect → retrain → gate)
│   ├── registry/              # optional MLflow registration helpers
│   └── reporting/             # JSON/HTML reports, Slack webhook
├── scripts/train.py, scripts/run_demo.py
├── dashboard/app.py
├── tests/                     # 23 tests
├── Dockerfile, docker-compose.yml, Makefile
└── .github/workflows/ci.yml
```

---

## Design notes / interview talking points

- **No train/serve skew**: every feature is computed from the transaction row
  itself; cumulative/velocity counters were deliberately removed after they
  caused time-trend drift false alarms and impossible online values.
- **Time index is not a drifting feature**: `step` is excluded from drift checks
  (policy `windows.exclude_features`); the model uses no raw timestamp.
- **Metric choice**: PR-AUC is the primary ranking metric because the positive
  class is ~1.7%; the *business* gate uses expected cost (FN=500, FP=5), while
  PR-AUC acts as a floor so a cheaper-but-worse-ranking model cannot be promoted.
- **Drift false-positive control**: the domain classifier requires AUC ≥ 0.65
  (warn) / 0.80 (critical) since a finite-sample classifier separates identical
  windows slightly above 0.5.
- **Calibration**: sigmoid calibration improves probability quality (Brier
  0.0068) and guards the low decision threshold; calibration is best-effort and
  falls back to the uncalibrated pipeline.

## Resume bullets (numbers from the runs above)

> **FraudGuard — Real-Time Fraud Detection & Drift Monitoring Pipeline** — Python, scikit-learn/LightGBM, FastAPI, MLflow, Streamlit, Docker
> - Built an end-to-end fraud detection pipeline on 60k time-ordered transactions with leakage-safe temporal splits, row-local online-safe features, class-balanced gradient-boosted trees, probability calibration and cost-based thresholding, achieving **0.77 PR-AUC / 0.94 ROC-AUC** vs 0.14 / 0.85 for a logistic baseline and cutting expected fraud cost by **32%**.
> - Implemented a configurable drift engine (PSI, KS, Wasserstein, Chi-square, prediction-score drift, domain-classifier multivariate check and rolling performance decay) with warn/critical policies and JSON/HTML reports.
> - Automated drift-triggered retraining with a champion/challenger gate and model backup/rollback: validated **100% detection recall and 0% false alarms** across injected covariate/concept/label-noise scenarios, auto-promoting the concept-shift challenger while rejecting harmful retrains under covariate shift and label noise.
> - Exposed scoring and feature attributions via FastAPI (`/score`, `/explain`, `/score/batch`), persisted predictions and delayed labels in SQLite (`/labels`, window loader), and built a Streamlit dashboard; shipped 23 tests, Docker Compose and GitHub Actions CI.

## Roadmap

1. Redis online feature store + migrate the prediction/label log from SQLite to PostgreSQL.
2. Kafka transaction replay and a Prefect/Airflow scheduled monitoring flow.
3. LightGBM + SHAP in the default install for native TreeSHAP explanations.
4. Drift-detector benchmark over repeated seeds (detection recall, mean delay, FAR).
5. Real PaySim benchmark run and load test (Locust) for p99 latency.
