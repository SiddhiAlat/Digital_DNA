"""Pydantic v2 schemas for the Digital DNA REST API (Section 12.3)."""

from __future__ import annotations

import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    model_version: str = "Digital DNA 1.0 (XGBoost + Temporal GRU)"
    data_source: str = "synthetic"  # "synthetic" or "oulad"
    is_synthetic: bool = True
    server_time: str


class StudentSummary(BaseModel):
    enrol_key: str
    code_module: str
    code_presentation: str
    id_student: int
    current_week: int
    risk: float
    band: str  # "Low", "Medium", "High"
    dna_drift: float = 0.0


class CohortOverviewResponse(BaseModel):
    total_students: int
    current_week: int
    band_counts: dict[str, int]
    mean_risk: float
    top_at_risk: list[StudentSummary]


class TimelinePoint(BaseModel):
    week: int
    risk: float
    band: str
    active_days: float
    clicks: float
    submissions_due: float
    submissions_made: float
    avg_score: Optional[float] = None
    dna_drift: float = 0.0


class StudentTimelineResponse(BaseModel):
    enrol_key: str
    timeline: list[TimelinePoint]


class DNABlockProfile(BaseModel):
    academic_score_percentile: float
    behavioural_score_percentile: float
    engagement_score_percentile: float
    dna_drift: float
    drift_academic: float
    drift_behavioural: float
    drift_engagement: float


class ReasonItem(BaseModel):
    feature: str
    text: str
    shap: float
    value: float


class ExplanationResponse(BaseModel):
    enrol_key: str
    week: int
    risk: float
    band: str
    reasons: list[ReasonItem]
    protective: list[ReasonItem]
    disclaimer: str


class AlertItem(BaseModel):
    alert_id: int
    enrol_key: str
    alert_week: int
    risk_at_alert: float
    severity: str
    status: str
    created_at: str


class InterventionCreate(BaseModel):
    enrol_key: str
    week: int
    teacher_id: str
    action_type: str = Field(..., description="email, mentor_call, tutor_meeting, resource_referral, counselling_referral, other")
    notes: Optional[str] = None
    follow_up_week: Optional[int] = None


class InterventionResponse(BaseModel):
    intervention_id: int
    enrol_key: str
    week: int
    teacher_id: str
    action_type: str
    notes: Optional[str]
    follow_up_week: Optional[int]
    created_at: str
    status: str = "active"


class OutcomeResponse(BaseModel):
    outcome_id: int
    intervention_id: int
    week_checked: int
    risk_before: float
    risk_after: float
    status: str  # "improved", "no_change", "worsened"
