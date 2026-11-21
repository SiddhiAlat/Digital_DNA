# DECISIONS.md — Design Decisions Log

## D001 — Synthetic data as default
**Decision:** Use synthetic OULAD-schema data as the default fallback when real OULAD CSVs are absent.
**Alternatives:** Require manual download; use a different public dataset.
**Reason:** No internet access in sandbox; synthetic data allows full pipeline development and testing. Config `use_synthetic_if_missing: true`.

## D002 — Label definition: Fail ≠ Dropout
**Decision:** `y_eventual = 1` only for `final_result == "Withdrawn"`. Fail/Distinction/Pass all → 0.
**Reason:** Withdrawal is an administrative act distinct from academic failure. Documented in spec Section 3.2.

## D003 — NaN date_unregistration for Withdrawn students
**Decision:** Impute withdrawal day as `last_click_day + 7`; flag `withdraw_day_imputed = True`; exclude these students from lead-time computations.
**Reason:** Spec Section 6.2 explicitly requires this handling. Lead-time computation requires a known withdrawal day.

## D004 — Split strategy
**Decision:** `grouped_student` split (by id_student, stratified by y_eventual). 70/15/15.
**Reason:** Prevents data leakage across splits when a student appears in multiple presentations.

## D005 — Protected attributes excluded from model features
**Decision:** gender, disability, age_band, imd_band, region, highest_education excluded from model inputs by default.
**Reason:** Spec Section 1.5 and fairness requirements. Available via `include_protected_as_features: true` for E12 experiment.

## D006 — Deployed model selection
**Decision:** See model comparison results in artifacts/metrics/. If B3 (XGBoost) and DNA-Net are within 0.01 PR-AUC on validation, prefer B3 for transparent TreeSHAP.
**Reason:** Spec Section 8.5. XGBoost offers exact SHAP explanations; GRU requires approximations.

## D007 — Exam NaN dates
**Decision:** Treat exams with NaN date as due on `module_presentation_length` day.
**Reason:** Spec Section 3.1 pitfall 5. Prevents exams from being incorrectly counted as "due" in early weeks.

## D008 — Debug mode
**Decision:** `--debug` flag limits data to 2 modules × 2 presentations (~3000 students synthetic), epochs ≤ 2, bootstrap_n = 50.
**Reason:** Fast iteration for development and testing without full pipeline run time.
