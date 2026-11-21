"""Test label computation and horizon logic (Section 6.3 & 15)."""

import numpy as np
import pandas as pd
import pytest

from digitaldna.data.labels import compute_labels


def test_labels_basic():
    """Verify y_eventual, y_h4, weeks_to_withdrawal on synthetic toy data."""
    df = pd.DataFrame({
        "week": [0, 1, 2, 3],
        "final_result": ["Withdrawn", "Withdrawn", "Pass", "Withdrawn"],
        "withdraw_day": [21.0, 45.0, np.nan, np.nan],  # week 0 as_of=7, week 1 as_of=14
        "withdraw_day_imputed": [False, False, False, True],
    })

    out = compute_labels(df)

    # Primary label
    assert list(out["y_eventual"]) == [1, 1, 0, 1]

    # Row 0: week 0 -> as_of = 7. withdraw_day = 21.
    # 21 in [7, 7+28) = [7, 35) -> True
    assert out.loc[0, "y_h4"] == 1
    assert out.loc[0, "weeks_to_withdrawal"] == (21 - 7) / 7.0  # 2 weeks

    # Row 2: Pass -> y_h4 = 0, weeks_to_withdrawal is NaN
    assert out.loc[2, "y_h4"] == 0
    assert np.isnan(out.loc[2, "weeks_to_withdrawal"])
