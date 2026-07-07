# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [SemVer](https://semver.org/).

## [Unreleased]

### Added — Phase 5: validation depth (external validity, calibration equity, utility)
- **Cross-dataset external validation** (`src/eval/cross_dataset.py`, `make cross-validate`):
  harmonizes BRFSS + NHANES onto a common 13-feature canonical space and measures
  transfer AUROC both ways. Result: a model trained on one survey and tested on the
  other — different population, instrument **and** target definition — **retains ~98%**
  of its discrimination (NHANES→BRFSS 0.759 vs within 0.776; BRFSS→NHANES 0.811 vs
  within 0.825). The strongest external-validity proxy possible without a non-US cohort.
- **Subgroup calibration curves** (`src/eval/validation_depth.py`, `make validation-depth`):
  per-group reliability + ECE on the isotonic-calibrated headline OOF. Every subgroup's
  ECE < 0.02 (sex ~0.007, race 0.006–0.019, age 0.004–0.012) — global calibration holds
  *within* each group. Calibration counterpart to the Phase-2 discrimination equity.
- **Decision-curve analysis on the headline model** — net benefit exceeds treat-all /
  treat-none across ~91% of the threshold range (e.g. +0.142 over treat-all at 0.30).
- `reports/external_validation.md` + figures (`outputs/figures/subgroup_calibration.png`,
  `decision_curve_headline.png`) + result CSVs.
- README limitation #3 (external validation) updated from "none" to the measured result.

### Added — Phase 4: publishable artifacts & governance
- **`MODEL_CARD.md`** (Mitchell et al. format) — model details, intended / out-of-scope
  use, factors, metrics, evaluation results (incl. the Phase-2 nested-CV, DeLong,
  survey-weighted and fairness numbers), and ethical caveats.
- **`DATASHEET.md`** (Gebru et al. format) — BRFSS + NHANES motivation, composition,
  collection, preprocessing (leakage guard, cycle harmonization, imputation), uses,
  distribution and maintenance.
- **`CITATION.cff`** — machine-readable citation metadata (GitHub-recognized).
- **Reproducible data:** `src/data/verify_data.py` + `data/CHECKSUMS.sha256` +
  `make verify-data` — SHA-256 manifest of the derived model-input tables (CI-friendly:
  skips cleanly on a data-less checkout). No DVC infra required.
- README: **Deployment & governance** section (Docker run, Streamlit Cloud / HF Spaces
  deploy paths, links to the governance docs) in both TR and EN.

### Fixed
- **Deterministic test imports**: added `pythonpath = ["."]` to the pytest config so
  `import src.*` resolves during collection regardless of CWD. The editable-install
  import finder is unreliable when the repo path contains spaces / non-ASCII characters
  (as here), which could make collection fail; this removes that fragility in dev and CI.
- Removed **ghost file references**: `PROJECT_README.md` (README structure tree ×2,
  `oral_defense_qa.md` ×2) and `notebooks/diabetes_pipeline_colab.ipynb`
  (`methodology.md` ×2, `oral_defense_qa.md` ×2) — neither existed; pointed to the real
  `README.md` quick-start, `Makefile`, and `notebooks/` files instead.

### Added — Phase 3: engineering hardening & CI/CD
- **Continuous integration** (`.github/workflows/ci.yml`): ruff lint + mypy +
  pytest with a coverage gate on Python 3.11 & 3.12, plus a Docker-build job that
  validates the serving image. Concurrency-cancel + pip caching.
- **Leakage-guard property tests** (`tests/test_leakage_guard.py`) — pin the core
  integrity claim: no glycemic / diagnosis-aware variable can appear in any served
  or research screening layer; the diagnosis-aware block exists only in the
  quarantined ceiling model. A future refactor that leaks now fails CI.
- **App-core tests** (`tests/test_predict_core.py`) — input encoding, risk banding,
  BMI/waist logic, and feature-row completeness for the user-facing predictor.
- **Model smoke tests** (`tests/test_smoke_models.py`, `slow`) — load the real
  `.joblib` app models and run an end-to-end prediction; self-skip when artifacts
  are absent (so CI stays green without shipping model binaries). 38 tests total.
- **Coverage gate** scoped to the pure library (`[tool.coverage]`): 78% ≥ 70%
  threshold; data/training/figure scripts excluded from the number.
- `requirements.lock` — fully resolved environment (`make lock`).
- `Makefile`: `test-all` target; `test` now runs the coverage gate; `.PHONY` fixed.

### Fixed
- mypy is now clean (6 pre-existing type issues resolved across `nhanes_download`,
  `survey_weighted`, `clinical_utility`, `make_importance_fig`, `run_bootstrap_ci`).
- ruff `make lint` now passes: safe auto-fixes applied (import sorting, unused
  imports, extraneous parens); the codebase's deliberate compact one-statement-per-
  line style (E701/E702) and `sys.path` entrypoints (E402) are accepted in config
  while all bug-catching rules (F/I/UP/B/C4) stay enforced.

### Added — Phase 2: rigor closed on the real headline models
- `src/eval/rigor_headline.py` (`make rigor-headline`) — runs the Phase-1 rigor
  tools on the **real LightGBM** headline family via out-of-fold predictions on
  the **NHANES multi-cycle** headline set (n=55,416), not a logistic surrogate.
  The L3 OOF AUROC reproduces the shipped headline (0.838) to the digit.
- `reports/rigor_headline_results.md` — real-model results: layered ablation with
  **DeLong** p-values (every block significant; diagnosis-aware ceiling +0.028,
  p≈3×10⁻²³⁹), **survey-weighted** eval (prevalence 0.395→0.324, AUROC unchanged),
  **MICE vs median** (no gain, p=0.75), and **fairness mitigation** (age balanced-acc
  gap halved, 0.147→0.066, by group-specific thresholds).
- Nested-CV headline number via `make tune` (now LogReg + LightGBM on NHANES-MC L3;
  random forest dropped as impractical to re-tune per fold at 55k rows).

### Fixed
- **Dependency incompatibility**: `lightgbm==4.5.0` cannot train under
  `scikit-learn==1.9.0` (`check_X_y()` lost `force_all_finite`), which broke
  `make train` / `make tune` / `make rigor-headline`. Pinned `lightgbm==4.6.0`
  (first release compatible with the removed-kwarg change) in `pyproject.toml`
  and `requirements.txt`.

### Changed
- README + `reports/scientific_rigor.md`: the layered-ablation and diagnosis-aware
  ceiling claims now cite DeLong p-values (not overlapping CIs); the survey-weight
  and imputation limitations are updated to reference the Phase-2 measurements;
  the "logistic-regression surrogate" caveat now points to the real-model results.

### Added — Phase 1: scientific rigor
- `src/eval/stats.py` — DeLong paired test for AUROC differences + single-AUROC
  CI (fast O(n log n) midrank; AUROC matches sklearn to 1e-9).
- `src/eval/survey_weighted.py` — population-representative prevalence/AUROC/Brier
  with a stratified PSU cluster bootstrap (uses `WTMEC2YR`/`SDMVSTRA`/`SDMVPSU`).
- `src/eval/clinical_utility.py` — operating-point table, Youden threshold, and
  decision-curve analysis (net benefit vs treat-all/none).
- `src/features/imputation.py` — configurable preprocessor with a MICE
  (`IterativeImputer`) option, drop-in for the training scripts' preprocessor.
- `src/models/tune.py` — nested k-fold CV + hyperparameter search (Optuna with a
  scikit-learn `RandomizedSearchCV` fallback).
- `src/eval/fairness.py` — fairness *mitigation*: group-specific thresholds +
  per-group isotonic recalibration + re-audit.
- `src/eval/rigor_demo.py` — end-to-end demo of all of the above on real NHANES
  data (`make rigor`); writes `outputs/rigor_*`.
- `tests/` — 21 unit tests for the pure functions (all passing).
- `reports/scientific_rigor.md` — write-up with the demo results and caveats.
- `Makefile`: `tune`, `rigor` targets; `optuna` added to the `train` extra.

### Changed
- Rebranded the project to **PreDx** (folder `Group13_AML_FinalProject_DiabetesProject`
  → `PreDx`; package `diabetes-risk` → `predx`; README/LICENSE/Docker/Makefile
  references updated). No code or model behavior changed.

### Added — Phase 0: reproducibility & tooling foundation
- Version control: `git` repository initialized with a comprehensive
  `.gitignore` (large data + `.joblib` model binaries kept out of git),
  `.gitattributes` (LF normalization, binary/doc classification).
- Reproducible environment: `pyproject.toml` with **exact-pinned** runtime
  dependencies, `train`/`dev` optional extras, and `ruff`/`mypy`/`pytest`
  configuration. Pinned `requirements.txt` + `requirements-dev.txt`.
- Containerization: multi-stage `Dockerfile` (Python 3.11 slim, non-root,
  healthcheck) + `docker-compose.yml` + `.dockerignore` + `.env.example`.
- Automation: `Makefile` covering the full pipeline (`data`, `train`, `eval`,
  `rebuild-models`, `app`) plus quality gates (`lint`, `format`, `typecheck`,
  `test`, `check`) and Docker targets.
- Developer hygiene: `.pre-commit-config.yaml` (ruff, nbstripout, large-file
  guard), `.python-version`, `data/README.md`.

### Notes
- `scikit-learn` is pinned to the version the shipped models were built with;
  on a local mismatch, `make rebuild-models` regenerates the app models.

## [0.1.0] — Baseline (pre-Phase-0)
The delivered academic project: leakage-free layered modeling on BRFSS +
NHANES (single- and multi-cycle), isotonic calibration, bootstrap CIs, a
subgroup-equity audit, a pre/post-pandemic temporal holdout, SHAP
explainability, a bilingual (TR/EN) Streamlit app, and full reports.
