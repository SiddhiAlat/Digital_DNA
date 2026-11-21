"""Alert policy: threshold selection on validation, consecutive-week alert triggers, severity bands."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

logger = logging.getLogger(__name__)


def select_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_precision: float = 0.60,
) -> float:
    """Select decision threshold on validation set (Section 8.4).

    Rule: the lowest threshold such that precision >= target_precision;
    if unattainable, choose the F1-maximising threshold.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    if len(np.unique(y_true)) < 2:
        return 0.5

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)

    # Thresholds has len = len(precisions) - 1
    # Match precisions with thresholds
    prec_at_thresh = precisions[:-1]
    rec_at_thresh = recalls[:-1]

    # Find thresholds where precision >= target_precision
    valid_idx = np.where(prec_at_thresh >= target_precision)[0]

    if len(valid_idx) > 0:
        # BUG-05 FIX: sklearn's precision_recall_curve returns thresholds in ascending order.
        # Precision increases as threshold increases. valid_idx[0] is the LOWEST threshold
        # that meets the precision floor, which also maximises recall among qualifying thresholds.
        chosen_thresh = float(thresholds[valid_idx[0]])
        logger.info("Found threshold %.4f meeting target precision %.2f (prec=%.4f)",
                    chosen_thresh, target_precision, prec_at_thresh[valid_idx[0]])
        return chosen_thresh

    # Fallback to F1-maximising threshold
    f1_scores = 2 * (prec_at_thresh * rec_at_thresh) / np.maximum(1e-9, prec_at_thresh + rec_at_thresh)
    best_idx = int(np.argmax(f1_scores))
    chosen_thresh = float(thresholds[best_idx])
    logger.warning("Target precision %.2f unattainable on validation set. Using F1-max threshold %.4f (F1=%.4f)",
                   target_precision, chosen_thresh, f1_scores[best_idx])
    return chosen_thresh


def first_alert_week(
    risk_by_week: pd.Series,
    tau: float,
    k: int = 2,
) -> float:
    """First week t where risk >= tau for k consecutive weeks (Section 16.3 of spec).

    risk_by_week must be indexed by week (sorted). Returns alert week or np.nan.
    """
    if len(risk_by_week) == 0:
        return float("nan")

    hit = (risk_by_week >= tau).astype(int)
    run = hit.rolling(k).sum()
    idx = run[run == k].index
    return float(idx[0]) if len(idx) > 0 else float("nan")


def assign_severity_band(risk: float | np.ndarray, tau: float) -> str | np.ndarray:
    """Assign Low, Medium, High severity bands based on risk score."""
    tau_eff = max(float(tau), 0.50)
    if isinstance(risk, (pd.Series, np.ndarray)):
        arr = np.asarray(risk)
        return np.where(arr >= tau_eff, "High", np.where(arr >= 0.30, "Medium", "Low"))

    if risk >= tau_eff:
        return "High"
    if risk >= 0.30:
        return "Medium"
    return "Low"
