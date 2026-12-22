PYTHON ?= python3
export PYTHONPATH := src

.PHONY: install train demo test lint serve dashboard clean

install:
	$(PYTHON) -m pip install -e ".[dev,serve,dashboard]"

train:
	$(PYTHON) scripts/train.py

demo:
	$(PYTHON) scripts/run_demo.py

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests scripts

serve:
	$(PYTHON) -m uvicorn fraudguard.serving.app:app --reload --port 8000

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py

clean:
	rm -rf artifacts/model.joblib artifacts/demo_report.json artifacts/drift_report.html .pytest_cache
