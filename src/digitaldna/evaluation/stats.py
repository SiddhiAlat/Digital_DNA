"""Statistical comparison: paired cluster bootstrap for delta PR-AUC (Section 10.5)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

logger = logging.getLogger(__name__)


def paired_bootstrap_delta_prauc(
    df: pd.DataFrame,
    prob_col_a: str,
    prob_col_b: str,
    label_col: str = "y_eventual",
    enrol_key_col: str = "enrol_key",
    n_bootstraps: int = 500,
    seed: int = 42,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Paired bootstrap on enrolments for ΔPR-AUC (Model A - Model B)."""
    rng = np.random.default_rng(seed)

    if enrol_key_col not in df.columns:
        df = df.copy()
        df[enrol_key_col] = (
            df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)
        )

    enrolments = df[enrol_key_col].unique()
    n_enrol = len(enrolments)
    grouped_indices = df.groupby(enrol_key_col).indices

    deltas = []
    for _ in range(n_bootstraps):
        sampled_keys = rng.choice(enrolments, size=n_enrol, replace=True)
        sampled_rows = []
        for k in sampled_keys:
            sampled_rows.extend(grouped_indices[k])

        sub_df = df.iloc[sampled_rows]
        y_true = sub_df[label_col].values
        if len(np.unique(y_true)) < 2:
            continue

        prauc_a = average_precision_score(y_true, sub_df[prob_col_a].values)
        prauc_b = average_precision_score(y_true, sub_df[prob_col_b].values)
        deltas.append(float(prauc_a - prauc_b))

    if not deltas:
        return {"delta_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "excludes_zero": False}

    arr = np.array(deltas)
    alpha = (1.0 - ci) / 2.0
    ci_low = float(np.percentile(arr, alpha * 100))
    ci_high = float(np.percentile(arr, (1.0 - alpha) * 100))
    delta_mean = float(np.mean(arr))
    excludes_zero = (ci_low > 0 and ci_high > 0) or (ci_low < 0 and ci_high < 0)

    return {
        "delta_mean": delta_mean,
        "delta_std": float(np.std(arr)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "excludes_zero": bool(excludes_zero),
        "ci_level": ci,
        "n_bootstraps": len(deltas),
    }
