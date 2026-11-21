"""Test demographic fairness audit metrics (Section 10.4 & 15)."""

import numpy as np
import pandas as pd
import pytest

from digitaldna.evaluation.fairness import run_fairness_audit


def test_fairness_audit_toy():
    """Verify MetricFrame and disparity computations on toy data."""
    df = pd.DataFrame({
        "risk_raw": [0.8, 0.2, 0.7, 0.3],
        "y_eventual": [1, 0, 1, 0],
        "audit_gender": ["M", "M", "F", "F"],
    })

    res = run_fairness_audit(df, attrs=["gender"], prob_col="risk_raw", label_col="y_eventual", tau=0.5)

    assert "gender" in res["attributes"]
    g_res = res["attributes"]["gender"]
    assert "demographic_parity_diff" in g_res
    assert "equalized_odds_diff" in g_res
