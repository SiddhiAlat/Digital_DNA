"""Test feature engineering hand-computations and bounds (Section 7 & 15)."""

import numpy as np
import pandas as pd
import pytest

from digitaldna.features.behavioural import compute_behavioural_features


def test_behavioural_features_basic():
    """Verify behavioural feature computations and zero streak logic."""
    df = pd.DataFrame({
        "code_module": ["AAA"] * 4,
        "code_presentation": ["2013B"] * 4,
        "id_student": [1001] * 4,
        "week": [0, 1, 2, 3],
        "clicks_w": [10, 0, 0, 5],
        "active_days_raw": [2, 0, 0, 1],
        "distinct_sites_w": [3, 0, 0, 2],
        "sessions_proxy_w": [4, 0, 0, 2],
        "prestart_clicks": [0, 0, 0, 0],
        "module_presentation_length": [240, 240, 240, 240],
    })

    class MockCfg:
        class features:
            rolling_windows = [2]
            baseline_weeks = 3

    out = compute_behavioural_features(df, MockCfg())

    # Cumulative clicks must be monotonically non-decreasing
    cum = out["beh__clicks_cum"].values
    assert (np.diff(cum) >= 0).all()

    # Zero week streak: at week 0: 0, week 1: 1, week 2: 2, week 3: 0
    streaks = out["beh__zero_week_streak"].values
    assert streaks[0] == 0
    assert streaks[1] == 1
    assert streaks[2] == 2
    assert streaks[3] == 0
