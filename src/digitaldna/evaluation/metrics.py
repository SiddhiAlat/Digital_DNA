"""Evaluation metrics: PR-AUC, ROC-AUC, F1, precision, recall, balanced accuracy, bootstrap CIs."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full set of classification metrics at given threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    # Handle single-class edge cases gracefully
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return {
            "pr_auc": float("nan"),
            "roc_auc": float("nan"),
            "f1": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "balanced_accuracy": float("nan"),
            "confusion_matrix": [[n_neg, 0], [0, n_pos]],
            "n_samples": len(y_true),
            "n_pos": n_pos,
            "threshold": threshold,
        }

    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "balanced_accuracy": bal_acc,
        "confusion_matrix": cm,
        "n_samples": len(y_true),
        "n_pos": n_pos,
        "threshold": threshold,
    }


def compute_per_week_metrics(
    df: pd.DataFrame,
    prob_col: str = "risk_raw",
    label_col: str = "y_eventual",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compute PR-AUC, ROC-AUC, and recall for each week t."""
    records = []
    for week, grp in df.groupby("week"):
        y_true = grp[label_col].values
        y_prob = grp[prob_col].values

        if len(np.unique(y_true)) < 2:
            continue

        pr_auc = float(average_precision_score(y_true, y_prob))
        roc_auc = float(roc_auc_score(y_true, y_prob))
        y_pred = (y_prob >= threshold).astype(int)
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        prec = float(precision_score(y_true, y_pred, zero_division=0))

        records.append({
            "week": int(week),
            "n_students": len(grp),
            "n_pos": int(y_true.sum()),
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "recall": rec,
            "precision": prec,
        })

    return pd.DataFrame(records)


def bootstrap_metric_ci(
    df: pd.DataFrame,
    prob_col: str,
    label_col: str,
    enrol_key_col: str = "enrol_key",
    threshold: float = 0.5,
    n_bootstraps: int = 200,
    seed: int = 42,
    ci: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Cluster bootstrap by resampling enrolments with replacement (Section 10.1)."""
    rng = np.random.default_rng(seed)

    if enrol_key_col not in df.columns:
        df = df.copy()
        df[enrol_key_col] = (
            df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)
        )

    enrolments = df[enrol_key_col].unique()
    n_enrol = len(enrolments)

    # Pre-group index by enrolment for speed
    grouped_indices = df.groupby(enrol_key_col).indices

    prauc_list = []
    rocauc_list = []
    f1_list = []

    for _ in range(n_bootstraps):
        sampled_keys = rng.choice(enrolments, size=n_enrol, replace=True)
        sampled_rows = []
        for k in sampled_keys:
            sampled_rows.extend(grouped_indices[k])

        sub_df = df.iloc[sampled_rows]
        y_true = sub_df[label_col].values
        y_prob = sub_df[prob_col].values

        if len(np.unique(y_true)) < 2:
            continue

        prauc_list.append(average_precision_score(y_true, y_prob))
        rocauc_list.append(roc_auc_score(y_true, y_prob))
        y_pred = (y_prob >= threshold).astype(int)
        f1_list.append(f1_score(y_true, y_pred, zero_division=0))

    alpha = (1.0 - ci) / 2.0

    def calc_ci(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"mean": float("nan"), "low": float("nan"), "high": float("nan")}
        arr = np.array(vals)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "low": float(np.percentile(arr, alpha * 100)),
            "high": float(np.percentile(arr, (1.0 - alpha) * 100)),
        }

    return {
        "pr_auc": calc_ci(prauc_list),
        "roc_auc": calc_ci(rocauc_list),
        "f1": calc_ci(f1_list),
    }
