"""Plain-English reason code generator translating SHAP attributions (Section 11.2)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _format_pretty_name(feat_name: str) -> str:
    """Make raw feature name human-readable."""
    name = feat_name.split("__")[-1] if "__" in feat_name else feat_name
    return name.replace("_", " ").title()


def render_reason(feature: str, value: float, shap_val: float) -> str:
    """Render a single risk-increasing feature attribution into a plain-English sentence."""
    try:
        if feature == "beh__clicks_change_prev2":
            abs_pct = abs(value) * 100
            return f"Online activity is down {abs_pct:.0f}% compared with the previous two weeks."

        if feature == "beh__days_since_last_activity":
            return f"No activity for {int(value)} days."

        if feature == "beh__zero_week_streak":
            return f"No activity at all for {int(value)} consecutive weeks."

        if feature == "beh__active_days_w":
            return f"Active on only {int(value)} of 7 days this week."

        if feature == "acad__submission_rate":
            pct = value * 100
            return f"Submitted only {pct:.0f}% of assessments due so far."

        if feature == "acad__n_missed":
            return f"Missed {int(value)} assessment(s) so far."

        if feature == "acad__avg_score":
            return f"Average assessment score is {value:.0f}%."

        if feature == "acad__score_trend":
            return f"Assessment scores are falling (trend {value:+.1f} points per assessment)."

        if feature == "acad__avg_lateness_days":
            return f"Submissions are on average {value:.1f} days late."

        if feature == "eng__forum_active" and value == 0:
            return "No participation in course forums."

        if feature == "eng__peer_z_clicks":
            return f"Activity is {abs(value):.1f} standard deviations below classmates this week."

        if feature == "eng__content_coverage":
            pct = value * 100
            return f"Has opened only {pct:.0f}% of available course materials."

        if feature == "dna__drift":
            return f"Overall pattern has moved far from this student's own earlier baseline (drift {value:.2f})."

    except Exception:
        pass

    # Standard fallback
    pretty = _format_pretty_name(feature)
    return f"{pretty} = {value:.1f} contributes to elevated risk."


def render_protective(feature: str, value: float, shap_val: float) -> str:
    """Render a protective factor (negative SHAP value)."""
    if feature == "acad__submission_rate" and value >= 0.95:
        return "Submitted all or almost all assessments on time."
    if feature == "acad__avg_score" and value >= 70:
        return f"Consistently strong assessment average ({value:.0f}%)."
    if feature == "beh__active_days_w" and value >= 5:
        return f"Regular study habits (active on {int(value)}/7 days this week)."
    if feature == "eng__forum_active" and value > 0:
        return "Active engagement in course discussions."
    
    pretty = _format_pretty_name(feature)
    return f"{pretty} is currently maintaining a protective buffer."


def generate_student_explanation(
    feature_names: list[str],
    feature_values: np.ndarray,
    shap_values: np.ndarray,
    risk: float,
    band: str,
    top_k_reasons: int = 4,
    top_k_protective: int = 2,
) -> dict[str, Any]:
    """Generate structured explainability payload for a single student-week observation."""
    # Forbidden / leakage check
    forbidden = {"final_result", "date_unregistration", "withdraw_day", "weeks_to_withdrawal"}
    for f in feature_names:
        if f in forbidden:
            raise ValueError(f"Leaky feature {f} present in explanation generation")

    # Risk-increasing features (shap > 0)
    pos_indices = [i for i, sv in enumerate(shap_values) if sv > 0]
    pos_indices.sort(key=lambda i: shap_values[i], reverse=True)

    reasons = []
    for i in pos_indices[:top_k_reasons]:
        feat = feature_names[i]
        val = float(feature_values[i])
        sv = float(shap_values[i])
        reasons.append({
            "feature": feat,
            "text": render_reason(feat, val, sv),
            "shap": sv,
            "value": val,
        })

    # Protective factors (shap < 0)
    neg_indices = [i for i, sv in enumerate(shap_values) if sv < 0]
    neg_indices.sort(key=lambda i: shap_values[i])  # most negative first

    protective = []
    for i in neg_indices[:top_k_protective]:
        feat = feature_names[i]
        val = float(feature_values[i])
        sv = float(shap_values[i])
        protective.append({
            "feature": feat,
            "text": render_protective(feat, val, sv),
            "shap": sv,
            "value": val,
        })

    return {
        "risk": float(risk),
        "band": band,
        "reasons": reasons,
        "protective": protective,
        "disclaimer": "Reasons represent statistical associations and risk indicators, not causal certainties. Teacher judgment is required.",
    }
