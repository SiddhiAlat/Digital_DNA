"""Fairness audit using Fairlearn MetricFrame (Section 10.4)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import precision_score

logger = logging.getLogger(__name__)


def run_fairness_audit(
    df: pd.DataFrame,
    attrs: list[str] | None = None,
    prob_col: str = "risk_raw",
    label_col: str = "y_eventual",
    tau: float = 0.5,
    min_n: int = 50,
) -> dict[str, Any]:
    """Audit model predictions across demographic groups per Section 10.4."""
    if attrs is None:
        attrs = ["gender", "disability", "age_band", "imd_band", "region", "highest_education"]

    df = df.copy()
    y_true = df[label_col].values.astype(int)
    y_pred = (df[prob_col].values >= tau).astype(int)

    results: dict[str, Any] = {}
    summary_rows = []

    metrics = {
        "tpr": true_positive_rate,
        "fpr": false_positive_rate,
        "selection_rate": selection_rate,
        "precision": lambda y, yp: precision_score(y, yp, zero_division=0),
        "count": lambda y, yp: len(y),
    }

    for attr in attrs:
        # Check column name with or without audit_ prefix
        col = attr if attr in df.columns else f"audit_{attr}"
        if col not in df.columns:
            logger.warning("Attribute %s not found in dataframe", col)
            continue

        # Drop NaN groups
        valid_mask = df[col].notna()
        if valid_mask.sum() == 0:
            continue

        sub_y_true = y_true[valid_mask]
        sub_y_pred = y_pred[valid_mask]
        sub_group = df.loc[valid_mask, col].astype(str)

        mf = MetricFrame(
            metrics=metrics,
            y_true=sub_y_true,
            y_pred=sub_y_pred,
            sensitive_features=sub_group,
        )

        dp_diff = float(demographic_parity_difference(sub_y_true, sub_y_pred, sensitive_features=sub_group))
        eo_diff = float(equalized_odds_difference(sub_y_true, sub_y_pred, sensitive_features=sub_group))

        by_group_df = mf.by_group
        # Flag small groups
        insufficient_groups = [
            grp for grp, cnt in by_group_df["count"].items() if cnt < min_n
        ]

        # Calculate max-min gaps
        tpr_gap = float(by_group_df["tpr"].max() - by_group_df["tpr"].min())
        fpr_gap = float(by_group_df["fpr"].max() - by_group_df["fpr"].min())

        attr_result = {
            "attribute": attr,
            "demographic_parity_diff": dp_diff,
            "equalized_odds_diff": eo_diff,
            "tpr_gap": tpr_gap,
            "fpr_gap": fpr_gap,
            "insufficient_sample_groups": insufficient_groups,
            "by_group": by_group_df.to_dict(orient="index"),
        }
        results[attr] = attr_result

        summary_rows.append({
            "attribute": attr,
            "n_groups": len(by_group_df),
            "dp_diff": dp_diff,
            "eo_diff": eo_diff,
            "tpr_gap": tpr_gap,
            "fpr_gap": fpr_gap,
            "n_small_groups": len(insufficient_groups),
        })

    summary_df = pd.DataFrame(summary_rows)
    return {
        "attributes": results,
        "summary_table": summary_df.to_dict(orient="records"),
    }
