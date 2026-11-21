"""Static/context features (ctx__) known at enrolment start."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def compute_static_features(
    df: pd.DataFrame,
    student_info: pd.DataFrame,
    courses: pd.DataFrame,
    cfg: Any,
) -> pd.DataFrame:
    """Add ctx__ features and audit_ columns to the student-week grid."""
    df = df.copy()
    enrol_keys = ["code_module", "code_presentation", "id_student"]

    # Merge student info
    si = student_info[
        [
            "code_module", "code_presentation", "id_student",
            "num_of_prev_attempts", "studied_credits",
            # Protected attrs (audit only)
            "gender", "region", "highest_education", "imd_band", "age_band", "disability",
        ]
    ].copy()

    df = df.merge(si, on=enrol_keys, how="left")

    # Context features
    df["ctx__num_prev_attempts"] = df["num_of_prev_attempts"].fillna(0).astype(float)
    df["ctx__studied_credits"] = df["studied_credits"].fillna(60).astype(float)
    df["ctx__registered_days_before_start"] = (-df["date_registration"]).clip(lower=0).astype(float)
    df["ctx__week"] = df["week"].astype(float)
    df["ctx__module_len"] = df["module_presentation_length"].astype(float)

    # Module one-hot
    for m in df["code_module"].unique():
        df[f"ctx__module_{m}"] = (df["code_module"] == m).astype(float)

    # Audit-only protected attributes (kept, not used as features by default)
    for col, alias in [
        ("gender", "audit_gender"),
        ("disability", "audit_disability"),
        ("age_band", "audit_age_band"),
        ("imd_band", "audit_imd_band"),
        ("region", "audit_region"),
        ("highest_education", "audit_highest_education"),
    ]:
        if col in df.columns:
            df[alias] = df[col]

    # Drop raw merge columns
    for col in ["gender", "region", "highest_education", "imd_band", "age_band", "disability",
                "num_of_prev_attempts", "studied_credits"]:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    return df
