"""Test reason code generation templates and safety (Section 11.2 & 15)."""

import pytest

from digitaldna.explain.reasons import render_reason, render_protective


def test_reason_templates_render():
    """Verify that templates render without exceptions."""
    r1 = render_reason("beh__active_days_w", 1.0, 0.4)
    assert "Active on only 1 of 7 days" in r1

    r2 = render_reason("acad__submission_rate", 0.6, 0.3)
    assert "Submitted only 60%" in r2

    r3 = render_reason("beh__zero_week_streak", 3.0, 0.5)
    assert "3 consecutive weeks" in r3

    # Fallback template
    r4 = render_reason("unknown_custom_metric", 12.5, 0.2)
    assert "contributes to elevated risk" in r4


def test_protective_templates():
    """Verify protective factor rendering."""
    p1 = render_protective("acad__submission_rate", 1.0, -0.2)
    assert "Submitted all or almost all assessments" in p1
