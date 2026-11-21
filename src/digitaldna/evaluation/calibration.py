"""Calibration evaluation metrics and reliability curve data (Section 10.3)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from digitaldna.models.calibrate import expected_calibration_error

logger = logging.getLogger(__name__)


def compute_calibration_curve_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute reliability diagram curve and calibration metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float).clip(0.0, 1.0)

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    brier = float(brier_score_loss(y_true, y_prob))
    ece = float(expected_calibration_error(y_true, y_prob, n_bins=n_bins))

    return {
        "prob_true": prob_true.tolist(),
        "prob_pred": prob_pred.tolist(),
        "brier_score": brier,
        "ece": ece,
        "n_bins": n_bins,
    }
