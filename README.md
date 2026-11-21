# Digital DNA — Explainable, Time-Aware Student Dropout Early-Warning System

## Quickstart

```bash
pip install -e .
pip install -r requirements-dev.txt
python -m digitaldna.cli build-data --debug
python -m digitaldna.cli all --debug
streamlit run src/digitaldna/app/dashboard/Home.py
```

## Architecture

```text
Raw OULAD CSVs
      |
      v
DuckDB Aggregation ---> student_week.parquet
      |
      +---> XGBoost (B3) ---> SHAP explanations
      |
      +---> DigitalDNANet (GRU) ---> Calibrated Risk
                         |
                         v
                  Alert Policy
                         |
              +----------+----------+
              |                     |
              v                     v
          FastAPI REST       Streamlit Dashboard
           (port 8000)           (port 8501)
                                    |
                                    v
                         SQLite (interventions,
                                 outcomes)
```

## Research Questions and Experiments

| Research Question | Experiment IDs |
|---|---|
| RQ1: Does feature fusion outperform single signals? | E1–E7 |
| RQ2: Does temporal modelling outperform snapshots? | E9, E10 |
| RQ3: Can the system detect risk early? | E9, earliness metrics |
| RQ4: Is the model fair across student groups? | E12, fairness audit |
| RQ5: Are SHAP explanations interpretable? | E6, E7, explain command |

## Results

See `artifacts/tables/` and `artifacts/metrics/` for experimental results and evaluation metrics.

The reported results are generated using synthetic data and should not be interpreted as validated real-world student dropout predictions.

## Limitations

- Trained using OULAD (UK Open University Learning Analytics Dataset); results may not generalise to Indian residential colleges.
- Clickstream activity is only a proxy for engagement and does not capture offline activities.
- The prediction label represents administrative withdrawal, not necessarily student disengagement.
- Real-world deployment requires validation and retraining using institution-specific data.

## Citation

Kuzilek, J., Hlosta, M., and Zdrahal, Z. "Open University Learning Analytics dataset." *Scientific Data*, 4, 170171 (2017).

## Screenshots

See `docs/` for dashboard screenshots.