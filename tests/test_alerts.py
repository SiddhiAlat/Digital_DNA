"""Test alert triggering and threshold policy (Section 8.4 & 15)."""

import numpy as np
import pandas as pd
import pytest

from digitaldna.models.alerts import first_alert_week, select_threshold


def test_first_alert_consecutive_rule():
    """Verify that alert fires only after k consecutive weeks above threshold."""
    # Week 0: 0.4, Week 1: 0.6, Week 2: 0.7 -> should alert at Week 2 for k=2, tau=0.5
    s = pd.Series([0.4, 0.6, 0.7, 0.3], index=[0, 1, 2, 3])
    alert_w = first_alert_week(s, tau=0.5, k=2)
    assert alert_w == 2.0

    # Never consecutive
    s2 = pd.Series([0.6, 0.2, 0.6, 0.2], index=[0, 1, 2, 3])
    alert_w2 = first_alert_week(s2, tau=0.5, k=2)
    assert np.isnan(alert_w2)
