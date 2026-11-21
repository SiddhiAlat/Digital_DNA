"""Build the student-week feature table using DuckDB for efficiency."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from digitaldna.data.labels import add_withdraw_day, compute_labels
from digitaldna.features.academic import compute_academic_features
from digitaldna.features.behavioural import compute_behavioural_features
from digitaldna.features.dna import compute_dna_features
from digitaldna.features.engagement import compute_engagement_features
from digitaldna.features.static import compute_static_features

logger = logging.getLogger(__name__)


def build_weekly_table(
    tables: dict[str, pd.DataFrame],
    cfg: Any,
    root: Path,
) -> pd.DataFrame:
    """Full pipeline: raw tables → student_week.parquet."""
    import duckdb

    courses = tables["courses"]
    student_info = tables["studentInfo"]
    student_reg = tables["studentRegistration"]
    student_vle = tables["studentVle"]
    assessments = tables["assessments"]
    student_assessment = tables["studentAssessment"]
    vle = tables["vle"]

    max_week = cfg.data.max_week

    interim_dir = root / cfg.paths.interim
    interim_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(interim_dir / "work.duckdb")

    con = duckdb.connect(db_path)

    logger.info("Building weekly click aggregates with DuckDB …")

    # Register pandas DataFrames directly with DuckDB
    con.register("student_vle_df", student_vle)
    con.register("student_info_df", student_info)
    con.register("student_reg_df", student_reg)
    con.register("courses_df", courses)
    con.register("assessments_df", assessments)
    con.register("student_assessment_df", student_assessment)
    con.register("vle_df", vle)

    # Weekly clicks aggregation (spec 16.1 adapted for in-memory DataFrames)
    con.execute("""
    CREATE OR REPLACE TABLE weekly_clicks AS
    SELECT code_module, code_presentation, id_student,
           CAST(FLOOR(date / 7.0) AS INTEGER) AS week,
           SUM(sum_click)                      AS clicks_w,
           COUNT(DISTINCT date)                AS active_days_raw,
           COUNT(DISTINCT id_site)             AS distinct_sites_w,
           COUNT(DISTINCT (CAST(date AS VARCHAR) || '_' || CAST(id_site AS VARCHAR))) AS sessions_proxy_w
    FROM student_vle_df
    WHERE date >= 0
    GROUP BY 1,2,3,4
    """)

    # Pre-start clicks per enrolment
    con.execute("""
    CREATE OR REPLACE TABLE prestart_clicks AS
    SELECT code_module, code_presentation, id_student,
           SUM(sum_click) AS prestart_clicks,
           MIN(date)      AS first_click_day_raw
    FROM student_vle_df
    WHERE date < 0
    GROUP BY 1,2,3
    """)

    # First activity day (including post-start)
    con.execute("""
    CREATE OR REPLACE TABLE first_activity AS
    SELECT code_module, code_presentation, id_student,
           MIN(date) AS first_click_day
    FROM student_vle_df
    WHERE date >= 0
    GROUP BY 1,2,3
    """)

    # Dense grid: every enrolment × every week still registered
    logger.info("Building dense enrolment × week grid …")
    grid = con.execute(f"""
    SELECT s.code_module, s.code_presentation, s.id_student,
           w.week,
           s.final_result,
           r.date_registration, r.date_unregistration,
           c.module_presentation_length
    FROM student_info_df s
    JOIN student_reg_df r USING (code_module, code_presentation, id_student)
    JOIN courses_df c USING (code_module, code_presentation)
    CROSS JOIN (SELECT range AS week FROM range(0, {max_week + 1})) w
    WHERE w.week <= LEAST({max_week}, CAST(c.module_presentation_length / 7 AS INTEGER))
      AND (r.date_unregistration IS NULL OR r.date_unregistration >= 7 * (w.week + 1))
    """).df()

    logger.info("Grid size: %d rows", len(grid))

    # Left-join weekly clicks
    weekly_clicks_df = con.execute("SELECT * FROM weekly_clicks").df()
    prestart_df = con.execute("SELECT * FROM prestart_clicks").df()
    first_act_df = con.execute("SELECT * FROM first_activity").df()

    con.close()

    # Merge into grid
    grid = grid.merge(weekly_clicks_df, on=["code_module", "code_presentation", "id_student", "week"], how="left")
    grid = grid.merge(prestart_df, on=["code_module", "code_presentation", "id_student"], how="left")
    grid = grid.merge(first_act_df, on=["code_module", "code_presentation", "id_student"], how="left")

    # Fill NaN activity with 0
    grid["clicks_w"] = grid["clicks_w"].fillna(0).astype("int64")
    grid["active_days_raw"] = grid["active_days_raw"].fillna(0).astype("int64")
    grid["distinct_sites_w"] = grid["distinct_sites_w"].fillna(0).astype("int64")
    grid["sessions_proxy_w"] = grid["sessions_proxy_w"].fillna(0).astype("int64")
    grid["prestart_clicks"] = grid["prestart_clicks"].fillna(0).astype("int64")

    # Add withdraw_day with imputation
    # First get unique enrolment info
    enrol_info = student_reg[["code_module", "code_presentation", "id_student", "date_unregistration"]].drop_duplicates()
    enrol_info = enrol_info.merge(
        student_info[["code_module", "code_presentation", "id_student", "final_result"]],
        on=["code_module", "code_presentation", "id_student"],
        how="left",
    )
    enrol_info = add_withdraw_day(enrol_info)

    # For imputed withdrawal days, use last click day + 7
    imputed_mask = enrol_info["withdraw_day_imputed"]
    if imputed_mask.any():
        # Compute last click day per enrolment
        last_click = student_vle[student_vle["date"] >= 0].groupby(
            ["code_module", "code_presentation", "id_student"]
        )["date"].max().reset_index()
        last_click.columns = ["code_module", "code_presentation", "id_student", "last_click_day"]
        last_click["last_click_day"] = last_click["last_click_day"].astype(float)
        enrol_info = enrol_info.merge(last_click, on=["code_module", "code_presentation", "id_student"], how="left")
        # Ensure withdraw_day is float64 so assignment of floats with NaNs never raises TypeError in pandas 3+
        enrol_info["withdraw_day"] = enrol_info["withdraw_day"].astype(float)
        imputed_mask_new = enrol_info["withdraw_day_imputed"]
        enrol_info.loc[imputed_mask_new, "withdraw_day"] = (
            enrol_info.loc[imputed_mask_new, "last_click_day"].astype(float) + 7.0
        )

        # BUG-13 FIX: Merge module_presentation_length BEFORE the fallback assignment
        # so the fallback uses the actual course length instead of the hardcoded magic number 100.
        if "module_presentation_length" not in enrol_info.columns:
            enrol_info = enrol_info.merge(
                courses[["code_module", "code_presentation", "module_presentation_length"]],
                on=["code_module", "code_presentation"],
                how="left",
            )

        # For students with no VLE clicks at all, last_click_day is NaN → withdraw_day still NaN.
        # Fall back to module_presentation_length (actual course length, not a magic number).
        still_nan = enrol_info["withdraw_day_imputed"] & enrol_info["withdraw_day"].isna()
        if still_nan.any():
            enrol_info.loc[still_nan, "withdraw_day"] = enrol_info.loc[still_nan, "module_presentation_length"].astype(float)

    # Merge withdraw_day info into grid
    grid = grid.merge(
        enrol_info[["code_module", "code_presentation", "id_student", "withdraw_day", "withdraw_day_imputed"]],
        on=["code_module", "code_presentation", "id_student"],
        how="left",
    )

    # Compute labels
    grid = compute_labels(grid)

    # Compute features
    logger.info("Computing behavioural features …")
    grid = compute_behavioural_features(grid, cfg)

    logger.info("Computing academic features …")
    grid = compute_academic_features(grid, assessments, student_assessment, cfg)

    logger.info("Computing engagement features …")
    grid = compute_engagement_features(grid, student_vle, vle, cfg)

    logger.info("Computing static/context features …")
    grid = compute_static_features(grid, student_info, courses, cfg)

    logger.info("Computing DNA fusion features …")
    grid = compute_dna_features(grid, cfg)

    # Ensure enrol_key is always present
    if "enrol_key" not in grid.columns:
        grid["enrol_key"] = (
            grid["code_module"].astype(str) + "_" +
            grid["code_presentation"].astype(str) + "_" +
            grid["id_student"].astype(str)
        )

    # Data validation (spec 7.7)
    logger.info("Validating data …")
    _validate_weekly_table(grid)

    logger.info("Weekly feature table complete: %d rows × %d cols", len(grid), grid.shape[1])
    return grid


def _validate_weekly_table(df: pd.DataFrame) -> None:
    """Assert data quality rules from spec Section 7.7."""
    errors = []

    # No duplicate (enrolment, week)
    keys = ["code_module", "code_presentation", "id_student", "week"]
    dup_count = df.duplicated(subset=keys).sum()
    if dup_count > 0:
        errors.append(f"Duplicate (enrolment, week) rows: {dup_count}")

    # No feature column all-NaN
    feature_cols = [c for c in df.columns if any(c.startswith(p) for p in ["acad__", "beh__", "eng__", "ctx__", "dna__"])]
    for col in feature_cols:
        if df[col].isna().all():
            errors.append(f"Feature column all-NaN: {col}")

    # Label rates
    label_rate = df.groupby(["code_module", "code_presentation"])["y_eventual"].mean()
    logger.info("Label rates (y_eventual) by module-presentation:\n%s", label_rate.to_string())

    # Monotonic cumulative columns
    cum_cols = [c for c in df.columns if "_cum" in c]
    enrol_keys = ["code_module", "code_presentation", "id_student"]
    for col in cum_cols:
        if col in df.columns:
            mono_check = df.groupby(enrol_keys)[col].apply(lambda x: (x.diff().fillna(0) >= -0.01).all())
            if not mono_check.all():
                bad = mono_check[~mono_check].index.tolist()[:3]
                logger.warning("Non-monotonic cumulative column %s in %d enrolments (e.g. %s)", col, (~mono_check).sum(), bad)

    # acad__n_due non-decreasing
    if "acad__n_due" in df.columns:
        mono_check = df.groupby(enrol_keys)["acad__n_due"].apply(lambda x: (x.diff().fillna(0) >= -0.01).all())
        if not mono_check.all():
            logger.warning("acad__n_due not monotonic in %d enrolments", (~mono_check).sum())

    if errors:
        for e in errors:
            logger.error("VALIDATION FAILED: %s", e)
        raise ValueError(f"Data validation failed: {errors}")

    logger.info("✓ Data validation passed")
