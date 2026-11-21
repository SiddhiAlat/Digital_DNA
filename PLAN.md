# PLAN.md — Implementation Plan

## Phase 0 — Scaffold [P0]
- [x] Create directory structure
- [x] README.md, MODEL_CARD.md, ETHICS.md, DECISIONS.md
- [x] config/config.yaml
- [x] pyproject.toml (ruff config)
- [x] requirements.txt, requirements-dev.txt
- [x] src/digitaldna/__init__.py
- [x] src/digitaldna/config.py (pydantic)
- [x] src/digitaldna/utils.py
- [x] src/digitaldna/cli.py (typer, all commands working)
- [x] Makefile, Dockerfile, docker-compose.yml
- [x] .gitignore
- [x] `pip install -e .` works
- [x] `python -m digitaldna.cli --help` lists commands
- [x] `pytest -q` runs (11 passed)
- [x] `ruff check .` clean

## Phase 1 — Data & Synthetic Fallback [P0]
- [x] src/digitaldna/data/synthetic.py
- [x] src/digitaldna/data/load.py
- [x] `build-data --debug` works

## Phase 2 — Weekly Feature Table & Labels [P0]
- [x] src/digitaldna/data/labels.py
- [x] src/digitaldna/data/build_weekly.py
- [x] src/digitaldna/data/splits.py
- [x] src/digitaldna/features/academic.py
- [x] src/digitaldna/features/behavioural.py
- [x] src/digitaldna/features/engagement.py
- [x] src/digitaldna/features/static.py
- [x] src/digitaldna/features/dna.py
- [x] src/digitaldna/features/registry.py
- [x] tests/test_leakage.py, test_labels.py, test_features.py
- [x] student_week.parquet + splits.json exist

## Phase 3 — Baselines & Ablations [P0]
- [x] src/digitaldna/models/baselines.py
- [x] src/digitaldna/evaluation/metrics.py
- [x] src/digitaldna/evaluation/report.py
- [x] E0-E8, E15 experiments
- [x] T2 + F3 generated

## Phase 4 — Digital DNA Network [P0]
- [x] src/digitaldna/models/dataset.py
- [x] src/digitaldna/models/dna_net.py
- [x] src/digitaldna/models/train_torch.py
- [x] src/digitaldna/models/calibrate.py
- [x] src/digitaldna/models/alerts.py
- [x] tests/test_models.py, test_alerts.py
- [x] E9-E11 metrics saved

## Phase 5 — Earliness, Calibration, Fairness [P0]
- [x] src/digitaldna/evaluation/earliness.py
- [x] src/digitaldna/evaluation/calibration.py
- [x] src/digitaldna/evaluation/fairness.py
- [x] src/digitaldna/evaluation/stats.py
- [x] tests/test_earliness.py, test_fairness.py

## Phase 6 — Explainability [P0]
- [x] src/digitaldna/explain/shap_explainer.py
- [x] src/digitaldna/explain/reasons.py
- [x] tests/test_reasons.py

## Phase 7 — Backend & DB [P1]
- [x] src/digitaldna/app/db.py
- [x] src/digitaldna/app/schemas.py
- [x] src/digitaldna/app/api.py
- [x] tests/test_api.py

## Phase 8 — Dashboard [P0]
- [x] Home.py + 6 pages
- [x] Case-study mode

## Phase 9 — Docs & Packaging [P0]
- [x] Final ruff + pytest pass
- [x] `python -m digitaldna.cli all --debug` succeeds
- [x] All D1-D11 delivered
