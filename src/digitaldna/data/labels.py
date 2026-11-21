"""Label computation: y_eventual, y_h4, weeks_to_withdrawal."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add y_eventual, y_h4, weeks_to_withdrawal columns to a student-week grid.

    Expects columns: final_result, week, withdraw_day (may be NaN), withdraw_day_imputed.

    Section 6.3 of spec.
    """
    df = df.copy()

    as_of = 7 * (df["week"] + 1)

    # Primary label
    df["y_eventual"] = (df["final_result"] == "Withdrawn").astype("int8")

    wd = df["withdraw_day"]

    # Secondary label: withdrawal within next horizon_weeks
    # y_h4 = 1 if Withdrawn AND withdrawal_day in [as_of, as_of + 28)
    df["y_h4"] = ((df["y_eventual"] == 1) & (wd >= as_of) & (wd < as_of + 28)).astype("int8")

    # Weeks to withdrawal (NaN for non-withdrawers)
    df["weeks_to_withdrawal"] = np.where(
        df["y_eventual"] == 1,
        (wd - as_of) / 7,
        np.nan,
    )

    return df


def add_withdraw_day(df: pd.DataFrame, last_click_days: "pd.Series | None" = None) -> pd.DataFrame:
    """Add withdraw_day column, flagging rows where date_unregistration is NaN.

    For Withdrawn students with NaN date_unregistration, sets withdraw_day_imputed=True
    and optionally imputes withdraw_day = last_click_day + 7 when last_click_days is provided.

    If last_click_days is None (default), the actual imputation of withdraw_day must be
    performed by the caller (see build_weekly.py) after computing per-enrolment last click.

    Args:
        df: Enrolment-level DataFrame with columns: final_result, date_unregistration.
        last_click_days: Optional Series indexed like df, with the last click day per
            enrolment. When provided, imputes withdraw_day = last_click_day + 7
            for flagged rows directly inside this function.

    This should be called on the enrolment-level table BEFORE creating the weekly grid.
    """
    df = df.copy()
    df["withdraw_day"] = df["date_unregistration"].copy()
    df["withdraw_day_imputed"] = False

    mask_withdrawn_no_date = (df["final_result"] == "Withdrawn") & df["date_unregistration"].isna()
    if mask_withdrawn_no_date.any():
        logger.debug(
            "%d enrolments are Withdrawn with NaN date_unregistration — imputing from last click",
            mask_withdrawn_no_date.sum(),
        )
        df.loc[mask_withdrawn_no_date, "withdraw_day_imputed"] = True

        # BUG-01 FIX: Perform the actual imputation here when last_click_days is provided.
        if last_click_days is not None:
            imputed_lcd = last_click_days[mask_withdrawn_no_date]
            df.loc[mask_withdrawn_no_date, "withdraw_day"] = imputed_lcd + 7

    return df
