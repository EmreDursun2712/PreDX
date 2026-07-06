# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [SemVer](https://semver.org/).

## [Unreleased]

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
