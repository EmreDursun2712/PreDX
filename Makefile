# PreDx project — task runner.
# Run `make` or `make help` to list targets.

PYTHON ?= python
PIP    ?= $(PYTHON) -m pip

.DEFAULT_GOAL := help
.PHONY: help install install-dev lock data verify-data train eval tune rigor \
        rigor-headline cross-validate validation-depth rebuild-models app lint format \
        typecheck test test-all check hooks docker-build docker-up docker-down clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# ── Environment ──────────────────────────────────────────────────────────────
install:  ## Install runtime + training deps (editable)
	$(PIP) install -e ".[train]"

install-dev:  ## Install everything incl. dev tooling + pre-commit hooks
	$(PIP) install -e ".[train,dev]"
	pre-commit install

lock:  ## Freeze the resolved environment to requirements.lock
	$(PIP) freeze --exclude-editable > requirements.lock
	@echo "Wrote requirements.lock"

# ── Data & modeling pipeline (mirrors README quick-start) ────────────────────
data:  ## Download + clean NHANES (single- and multi-cycle)
	$(PYTHON) -m src.data.nhanes_download
	$(PYTHON) -m src.data.nhanes_clean
	$(PYTHON) -m src.data.nhanes_multicycle

verify-data:  ## Check derived data tables against data/CHECKSUMS.sha256
	$(PYTHON) -m src.data.verify_data

train:  ## Train research models (BRFSS + NHANES J + multi-cycle)
	$(PYTHON) -m src.models.train_brfss
	$(PYTHON) -m src.models.train_nhanes
	$(PYTHON) -m src.models.train_nhanes_multicycle

eval:  ## Bootstrap CIs, calibration CV, subgroup audit (resumable)
	$(PYTHON) -m src.eval.run_bootstrap_ci
	$(PYTHON) -m src.eval.calibration_cv
	$(PYTHON) -m src.eval.subgroup_audit

rebuild-models:  ## Rebuild app models against the local scikit-learn
	$(PYTHON) -m src.app.rebuild_models

# ── Phase 1: scientific rigor ────────────────────────────────────────────────
tune:  ## Nested-CV + hyperparameter search on the NHANES L3 model
	$(PYTHON) -m src.models.tune

rigor:  ## DeLong + survey-weighted + decision-curve + fairness demo on real data
	$(PYTHON) -m src.eval.rigor_demo

rigor-headline:  ## Same rigor on the REAL LightGBM headline models (MC ablation/ceiling + J survey weights)
	$(PYTHON) -m src.eval.rigor_headline

# ── Phase 5: validation depth ────────────────────────────────────────────────
cross-validate:  ## Cross-dataset transfer AUROC (train BRFSS↔NHANES on common features)
	$(PYTHON) -m src.eval.cross_dataset

validation-depth:  ## Subgroup calibration curves + headline decision-curve analysis
	$(PYTHON) -m src.eval.validation_depth

# ── App ──────────────────────────────────────────────────────────────────────
app:  ## Launch the Streamlit app on http://localhost:8501
	streamlit run app.py

# ── Quality gates ────────────────────────────────────────────────────────────
lint:  ## Lint with ruff
	ruff check src views tests app.py

format:  ## Auto-format with ruff
	ruff format src views app.py
	ruff check --fix src views app.py

typecheck:  ## Static type-check with mypy
	mypy

test:  ## Run fast tests with the coverage gate (use TEST_ARGS for extras)
	pytest -m "not slow" --cov=src --cov-report=term-missing $(TEST_ARGS)

test-all:  ## Run every test incl. slow model smoke tests (needs .joblib artifacts)
	pytest --cov=src --cov-report=term-missing $(TEST_ARGS)

check: lint typecheck test  ## Run all quality gates

hooks:  ## Run pre-commit on all files
	pre-commit run --all-files

# ── Docker ───────────────────────────────────────────────────────────────────
docker-build:  ## Build the serving image
	docker build -t predx:0.1.0 .

docker-up:  ## Build (if needed) and run the app via compose
	docker compose up --build

docker-down:  ## Stop and remove the compose stack
	docker compose down

# ── Housekeeping ─────────────────────────────────────────────────────────────
clean:  ## Remove caches and build artifacts (keeps data + models)
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist *.egg-info
