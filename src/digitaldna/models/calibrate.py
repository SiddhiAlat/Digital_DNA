"""Probability calibration: Isotonic regression and Platt scaling."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

logger = logging.getLogger(__name__)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width or quantile bins."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    
    bin_limits = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        low, high = bin_limits[i], bin_limits[i + 1]
        mask = (y_prob >= low) & (y_prob <= high if i == n_bins - 1 else y_prob < high)
        bin_count = mask.sum()
        if bin_count > 0:
            bin_acc = y_true[mask].mean()
            bin_conf = y_prob[mask].mean()
            ece += (bin_count / n) * abs(bin_acc - bin_conf)

    return float(ece)


def calibrate_probabilities(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    test_probs: np.ndarray,
    method: str = "isotonic",
) -> np.ndarray:
    """Fit calibrator on validation probabilities and transform test probabilities.
    
    Section 8.3 of spec.
    """
    val_probs = np.asarray(val_probs).clip(0.0, 1.0)
    val_y = np.asarray(val_y).astype(int)
    test_probs = np.asarray(test_probs).clip(0.0, 1.0)

    try:
        if method == "isotonic":
            calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            calibrator.fit(val_probs, val_y)
            return np.asarray(calibrator.transform(test_probs))
        else:
            # Platt scaling (Logistic Regression on log-odds)
            eps = 1e-6
            clipped_val = np.clip(val_probs, eps, 1 - eps)
            log_odds_val = np.log(clipped_val / (1 - clipped_val)).reshape(-1, 1)
            clf = LogisticRegression()
            clf.fit(log_odds_val, val_y)
            
            clipped_test = np.clip(test_probs, eps, 1 - eps)
            log_odds_test = np.log(clipped_test / (1 - clipped_test)).reshape(-1, 1)
            return clf.predict_proba(log_odds_test)[:, 1]
    except Exception as e:
        logger.warning("Calibration with %s failed (%s); returning uncalibrated probabilities", method, e)
        return test_probs


def evaluate_calibration(
    y_true: np.ndarray,
    y_prob_uncal: np.ndarray,
    y_prob_cal: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier score and ECE before and after calibration."""
    brier_before = float(brier_score_loss(y_true, y_prob_uncal))
    brier_after = float(brier_score_loss(y_true, y_prob_cal))
    ece_before = expected_calibration_error(y_true, y_prob_uncal, n_bins=n_bins)
    ece_after = expected_calibration_error(y_true, y_prob_cal, n_bins=n_bins)

    return {
        "brier_before": brier_before,
        "brier_after": brier_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "improved_brier": brier_after < brier_before,
        "improved_ece": ece_after < ece_before,
    }
