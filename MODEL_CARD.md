# Model Card — Digital DNA Dropout Early-Warning System

## Model Details
- **Name:** Digital DNA Early-Warning System v0.1
- **Type:** Deployed: XGBoost (B3) / DigitalDNANet (GRU) depending on validation performance
- **Date:** November 2026
- **Framework:** XGBoost, PyTorch, scikit-learn

## Intended Use
- **Primary use:** Assist university teaching staff in identifying students at risk of withdrawal, to trigger early, supportive interventions.
- **Out-of-scope use:** Automatic grading, punitive action, student-facing display, admissions decisions, surveillance.

## Training Data & Splits
- Dataset: OULAD (Open University Learning Analytics Dataset), synthetic fallback for development.
- Split: 70% train / 15% val / 15% test, grouped by `id_student` (no student appears in two splits), stratified by dropout label.
- Protected attributes (gender, disability, age_band, imd_band, region) are **excluded from model inputs** by default.

## Features Used & Excluded
- **Included:** academic (acad__), behavioural (beh__), engagement (eng__), context (ctx__), DNA fusion (dna__)
- **Excluded (leakage prevention):** final_result, date_unregistration, withdraw_day, weeks_to_withdrawal
- **Excluded (privacy):** gender, disability, age_band, imd_band, region, highest_education (kept only for fairness audit under `audit_` prefix)

## Metrics with CIs
*Filled from real artifacts after pipeline run.*

## Earliness Results
*Filled from real artifacts.*

## Calibration
*Filled from real artifacts.*

## Fairness Findings
*Filled from real artifacts. See artifacts/tables/T5_fairness.csv for full results.*

Fairness evaluation is performed across gender, disability, age_band, imd_band, region, and highest_education. Groups with n < 50 are flagged as "insufficient data."

Disparities are reported honestly. The model is not certified as "fair." Threshold review per subgroup is listed as future mitigation.

## Limitations
- OULAD is UK distance-learning; predictions on Indian residential college students may be inaccurate.
- Clicks proxy engagement; offline activity is invisible.
- Label = administrative withdrawal, not engagement drop.
- Synthetic data used if real OULAD not downloaded; results will differ from real data.
- Model may exhibit temporal drift as cohort behaviour changes.

## Ethical Considerations
- Teacher always makes the final decision; model only recommends.
- No student-facing display of risk scores.
- Audit log records every profile view.
- See ETHICS.md for full discussion.

## Versioning
v0.1 — initial release, synthetic data validation.
