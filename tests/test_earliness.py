"""Test earliness and lead-time calculations (Section 10.2 & 15)."""

import numpy as np
import pandas as pd
import pytest

from digitaldna.evaluation.earliness import compute_earliness_metrics


def test_earliness_toy():
    """Verify lead time calculation on toy student trajectories."""
    df = pd.DataFrame({
        "enrol_key": ["A", "A", "B", "B"],
        "week": [0, 1, 0, 1],
        "risk_raw": [0.6, 0.7, 0.1, 0.2],
        "y_eventual": [1, 1, 0, 0],
        "withdraw_day": [28.0, 28.0, np.nan, np.nan],  # withdraw_week = 4
        "withdraw_day_imputed": [False, False, False, False],
    })

    res = compute_earliness_metrics(df, tau=0.5, k_consecutive=2, early_weeks=[3])

    # Student A alerted at week 1. withdraw_week = 4. lead_time = 4 - 1 = 3 weeks.
    assert res["n_withdrawers"] == 1
    assert res["n_alerted_withdrawers"] == 1
    assert res["lead_time_median"] == 3.0
    assert res["early_recalls"]["early_recall@week_3"] == 1.0
