"""Test data leakage prevention rules (Section 6.4 & 15)."""

import numpy as np
import pandas as pd
import pytest

from digitaldna.models.baselines import select_feature_columns


def test_no_forbidden_columns_in_model_matrices():
    """Verify that forbidden / ground-truth columns are never in feature matrices."""
    forbidden = [
        "final_result", "date_unregistration", "withdraw_day", "weeks_to_withdrawal",
        "y_eventual", "y_h4"
    ]
    
    mock_df = pd.DataFrame({
        "acad__avg_score": [70.0],
        "beh__clicks_w": [15.0],
        "eng__forum_active": [1.0],
        "ctx__week": [2],
        "final_result": ["Withdrawn"],
        "date_unregistration": [40.0],
        "withdraw_day": [40.0],
        "weeks_to_withdrawal": [4.0],
        "y_eventual": [1],
        "y_h4": [0],
        "audit_gender": ["F"],
    })

    cols = select_feature_columns(mock_df, feature_set="all", include_protected=False)

    for f in forbidden:
        assert f not in cols, f"Forbidden column {f} leaked into feature set!"
    assert "audit_gender" not in cols, "Protected attribute audit_gender leaked into standard feature set!"
