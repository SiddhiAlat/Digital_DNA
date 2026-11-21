# Digital DNA — Explainable, Time-Aware Student Dropout Early-Warning System

## Quickstart (≤ 6 commands)
```bash
cd digital-dna
pip install -e .
pip install -r requirements-dev.txt
python -m digitaldna.cli build-data --debug
python -m digitaldna.cli all --debug
streamlit run src/digitaldna/app/dashboard/Home.py
```

## Architecture
```
raw OULAD CSVs
      │
      ▼
  DuckDB aggregation ──► student_week.parquet
      │
      ├──► XGBoost (B3) ──► SHAP reasons
      └──► DigitalDNANet (GRU) ──► calibrated risk
                 │
                 ▼
         Alert policy (τ, consecutive weeks)
                 │
      ┌──────────┴──────────┐
      ▼                     ▼
  FastAPI REST          Streamlit Dashboard
  (port 8000)           (port 8501)
                             │
                             ▼
                    SQLite (interventions, outcomes)
```

## RQ → Experiment Map
| RQ | Experiment IDs |
|---|---|
| RQ1: Fusion beats single signal? | E1, E2, E3, E4, E5, E6, E7 |
| RQ2: Temporal > snapshot? | E9, E10 |
| RQ3: Early detection? | E9, earliness metrics |
| RQ4: Fairness? | E12, fairness audit |
| RQ5: SHAP agrees with intuition? | E6, E7, explain command |

## Results (from real artifacts)
See `artifacts/tables/` for full results. Key metrics generated from synthetic data.

## Limitations
- Trained on OULAD (UK Open University distance-learning); results may not generalise to Indian residential colleges.
- Clicks are a proxy for engagement; they miss offline activities.
- Label = administrative withdrawal, not "disengagement".
- Model trained on historical data; real-world deployment requires retraining on local data.

## Citation
Kuzilek, J., Hlosta, M., Zdrahal, Z. "Open University Learning Analytics dataset." *Scientific Data* 4, 170171 (2017).

## Screenshots
See `docs/` for dashboard screenshots.
