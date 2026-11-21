"""Earliness evaluation: lead time, early recall@k, alert burden, precision-at-alert (Section 10.2)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from digitaldna.models.alerts import first_alert_week

logger = logging.getLogger(__name__)


def compute_earliness_metrics(
    df: pd.DataFrame,
    tau: float,
    k_consecutive: int = 2,
    early_weeks: list[int] | None = None,
    prob_col: str = "risk_raw",
    enrol_key_col: str = "enrol_key",
) -> dict[str, Any]:
    """Compute earliness metrics on test set per Section 10.2 of spec."""
    if early_weeks is None:
        early_weeks = [3, 5, 8, 12]

    df = df.copy()
    if enrol_key_col not in df.columns:
        df[enrol_key_col] = (
            df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)
        )

    # 1. Per-enrolment first alert week
    alert_info = {}
    for enrol_key, grp in df.groupby(enrol_key_col):
        grp_sorted = grp.sort_values("week").set_index("week")
        alert_w = first_alert_week(grp_sorted[prob_col], tau=tau, k=k_consecutive)
        
        # Ground truth info
        y_eventual = int(grp["y_eventual"].max())
        withdraw_day = grp["withdraw_day"].iloc[0] if "withdraw_day" in grp.columns else np.nan
        is_imputed = bool(grp["withdraw_day_imputed"].iloc[0]) if "withdraw_day_imputed" in grp.columns else False
        
        withdraw_week = np.nan
        if not pd.isna(withdraw_day):
            try:
                withdraw_week = float(np.floor(float(withdraw_day) / 7.0))
            except Exception:
                withdraw_week = np.nan

        alert_info[enrol_key] = {
            "enrol_key": enrol_key,
            "y_eventual": y_eventual,
            "first_alert_week": alert_w,
            "has_alert": not np.isnan(alert_w),
            "withdraw_day": withdraw_day,
            "withdraw_day_imputed": is_imputed,
            "withdraw_week": withdraw_week,
        }

    alert_df = pd.DataFrame.from_dict(alert_info, orient="index")

    # 2. Lead time on non-imputed withdrawers
    withdrawer_mask = (alert_df["y_eventual"] == 1) & (~alert_df["withdraw_day_imputed"]) & (alert_df["withdraw_day"].notna())
    withdrawers = alert_df[withdrawer_mask].copy()

    alerted_withdrawers = withdrawers[withdrawers["has_alert"]].copy()
    if len(alerted_withdrawers) > 0:
        alerted_withdrawers["lead_time"] = (
            alerted_withdrawers["withdraw_week"] - alerted_withdrawers["first_alert_week"]
        )
        lead_times = alerted_withdrawers["lead_time"].values
        median_lead = float(np.median(lead_times))
        q25 = float(np.percentile(lead_times, 25))
        q75 = float(np.percentile(lead_times, 75))
        pct_lead_ge_2 = float((lead_times >= 2).mean() * 100)
        pct_lead_ge_4 = float((lead_times >= 4).mean() * 100)
    else:
        lead_times = np.array([])
        median_lead = float("nan")
        q25 = float("nan")
        q75 = float("nan")
        pct_lead_ge_2 = 0.0
        pct_lead_ge_4 = 0.0

    # 3. Early Recall @ week k
    total_withdrawers = len(withdrawers)
    early_recall = {}
    for k in early_weeks:
        if total_withdrawers > 0:
            alerted_by_k = (withdrawers["has_alert"]) & (withdrawers["first_alert_week"] <= k)
            early_recall[f"early_recall@week_{k}"] = float(alerted_by_k.sum() / total_withdrawers)
        else:
            early_recall[f"early_recall@week_{k}"] = 0.0

    # 4. Alert burden & false alarms
    non_withdrawers = alert_df[alert_df["y_eventual"] == 0]
    n_non_with = len(non_withdrawers)
    cum_false_alarms = int(non_withdrawers["has_alert"].sum())
    cum_false_alarm_rate = float(cum_false_alarms / max(1, n_non_with))

    total_alerted = int(alert_df["has_alert"].sum())
    alerted_and_withdrew = int((alert_df["has_alert"] & (alert_df["y_eventual"] == 1)).sum())
    precision_at_alert = float(alerted_and_withdrew / max(1, total_alerted))

    # Alerts per 100 students per week
    weekly_students = df.groupby("week")[enrol_key_col].nunique()
    weekly_alerts = df[df[prob_col] >= tau].groupby("week")[enrol_key_col].nunique()
    alert_burden_series = (weekly_alerts / weekly_students * 100).fillna(0)
    mean_alert_burden = float(alert_burden_series.mean())

    return {
        "tau": tau,
        "n_enrolments": len(alert_df),
        "n_withdrawers": total_withdrawers,
        "n_alerted_withdrawers": len(alerted_withdrawers),
        "lead_time_median": median_lead,
        "lead_time_q25": q25,
        "lead_time_q75": q75,
        "pct_lead_ge_2wks": pct_lead_ge_2,
        "pct_lead_ge_4wks": pct_lead_ge_4,
        "early_recalls": early_recall,
        "cum_false_alarm_rate": cum_false_alarm_rate,
        "precision_at_alert": precision_at_alert,
        "mean_alert_burden_per_100": mean_alert_burden,
        "lead_times": lead_times.tolist(),
    }
