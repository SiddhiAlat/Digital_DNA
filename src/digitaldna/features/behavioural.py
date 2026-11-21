"""Behavioural features (beh__) from studentVle click log."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_behavioural_features(df: pd.DataFrame, cfg: Any) -> pd.DataFrame:
    """Add beh__ features to the student-week grid.

    Expects the grid to have columns: code_module, code_presentation, id_student,
    week, clicks_w, active_days_raw, sessions_proxy_w, prestart_clicks,
    first_click_day, module_presentation_length.
    """
    df = df.copy()
    rolling_windows = cfg.features.rolling_windows  # e.g. [2, 4]
    enrol_keys = ["code_module", "code_presentation", "id_student"]

    # Sort for rolling computations
    df = df.sort_values(enrol_keys + ["week"]).reset_index(drop=True)

    # --- Basic weekly features ---
    df["beh__clicks_w"] = df["clicks_w"].fillna(0).astype(float)
    df["beh__active_days_w"] = df["active_days_raw"].fillna(0).astype(float)
    df["beh__sessions_proxy_w"] = df["sessions_proxy_w"].fillna(0).astype(float)

    # --- Cumulative clicks ---
    df["beh__clicks_cum"] = df.groupby(enrol_keys)["beh__clicks_w"].cumsum()

    # --- Pre-start clicks (static per enrolment) ---
    df["beh__prestart_clicks"] = df["prestart_clicks"].fillna(0).astype(float)

    # --- Days since last activity ---
    # as_of_day = 7 * (week + 1)
    # We need to compute this from the click log — we approximate using the grid
    # For each row (e, t), days since last click = as_of_day - last_click_day_up_to_t
    df["beh__days_since_last_activity"] = _compute_days_since_last(df, enrol_keys)

    # --- Never active flag ---
    df["beh__never_active"] = (df.groupby(enrol_keys)["beh__clicks_cum"].transform("first") == 0).astype(float)
    # Actually: never active up to week t
    df["beh__never_active"] = (df["beh__clicks_cum"] == 0).astype(float)

    # --- First activity day ---
    # first_click_day is per enrolment from load; may be absent in unit tests
    if "first_click_day" in df.columns:
        df["beh__first_activity_day"] = df["first_click_day"].astype(float)
    else:
        df["beh__first_activity_day"] = float("nan")
    # Impute with module_presentation_length where NaN
    mask_nan = df["beh__first_activity_day"].isna()
    df.loc[mask_nan, "beh__first_activity_day"] = df.loc[mask_nan, "module_presentation_length"].astype(float)
    # Recompute never_active based on cumulative clicks
    df["beh__never_active"] = (df["beh__clicks_cum"] == 0).astype(float)

    # --- Zero-week streak ---
    df["beh__zero_week_streak"] = _compute_zero_streak(df, enrol_keys)

    # --- Rolling mean/std ---
    for k in rolling_windows:
        grouped = df.groupby(enrol_keys)["beh__clicks_w"]
        df[f"beh__clicks_roll{k}_mean"] = grouped.transform(
            lambda x: x.rolling(k, min_periods=1).mean()
        )
        df[f"beh__clicks_roll{k}_std"] = grouped.transform(
            lambda x: x.rolling(k, min_periods=1).std().fillna(0)
        )

    # --- Click change vs previous 2 weeks ---
    def clicks_change(x: pd.Series) -> pd.Series:
        mean_prev2 = x.shift(1).rolling(2, min_periods=1).mean()
        return (x - mean_prev2) / (mean_prev2 + 1)

    df["beh__clicks_change_prev2"] = df.groupby(enrol_keys)["beh__clicks_w"].transform(clicks_change)
    df.loc[df["week"] < 2, "beh__clicks_change_prev2"] = 0.0

    # --- Active days change vs previous 2 ---
    def active_change(x: pd.Series) -> pd.Series:
        mean_prev2 = x.shift(1).rolling(2, min_periods=1).mean()
        return (x - mean_prev2) / (mean_prev2 + 1)

    df["beh__active_days_change_prev2"] = df.groupby(enrol_keys)["beh__active_days_w"].transform(active_change)
    df.loc[df["week"] < 2, "beh__active_days_change_prev2"] = 0.0

    # --- Clicks trend (OLS slope over last 4 weeks) ---
    df["beh__clicks_trend4"] = df.groupby(enrol_keys)["beh__clicks_w"].transform(_ols_slope_4)

    return df


def _compute_days_since_last(df: pd.DataFrame, enrol_keys: list[str]) -> pd.Series:
    """Compute days since last activity for each student-week row."""
    result = pd.Series(index=df.index, dtype=float)
    df["as_of_day"] = 7 * (df["week"] + 1)

    for key, group in df.groupby(enrol_keys):
        group = group.sort_values("week")
        last_click_days = []
        last_seen = np.nan

        for _, row in group.iterrows():
            # Last click in this week: approximate as (week * 7 + active days - 1) or week * 7
            if row["beh__clicks_w"] > 0:
                # Clicked this week: last click was sometime in [week*7, week*7+6]
                # BUG-02 FIX: clamp active_days_raw to [0,7] before subtracting 1
                # to avoid week*7 - 1 when active_days_raw is 0 despite clicks > 0.
                active_days_safe = max(int(row["active_days_raw"]), 1)
                last_seen = row["week"] * 7 + min(active_days_safe - 1, 6)
            last_click_days.append(last_seen)

        for idx, (_, row) in enumerate(group.iterrows()):
            lc = last_click_days[idx]
            as_of = row["as_of_day"]
            if np.isnan(lc):
                # Never clicked: spec says use 7*(t+1)+1
                result[row.name] = as_of + 1
            else:
                result[row.name] = as_of - lc

    return result


def _compute_zero_streak(df: pd.DataFrame, enrol_keys: list[str]) -> pd.Series:
    """Consecutive trailing zero-click weeks ending at week t."""
    result = pd.Series(0.0, index=df.index)

    for _, group in df.groupby(enrol_keys):
        group = group.sort_values("week")
        streak = 0
        for idx, row in group.iterrows():
            if row["beh__clicks_w"] == 0:
                streak += 1
            else:
                streak = 0
            result[idx] = streak

    return result


def _ols_slope_4(x: pd.Series) -> pd.Series:
    """OLS slope of x over last 4 weeks, 0 if fewer than 3 points."""
    result = pd.Series(0.0, index=x.index)
    for i in range(len(x)):
        window = x.iloc[max(0, i - 3) : i + 1]
        if len(window) < 3:
            result.iloc[i] = 0.0
        else:
            t = np.arange(len(window), dtype=float)
            slope = np.polyfit(t, window.values, 1)[0]
            result.iloc[i] = float(slope)
    return result
