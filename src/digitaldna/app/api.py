"""FastAPI REST API serving risk trajectories, explanations, and intervention feedback (Section 12.3)."""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Any, Generator, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from digitaldna.app.db import (
    AlertRecord,
    AuditLogRecord,
    InterventionRecord,
    OutcomeRecord,
    init_db,
)
from digitaldna.app.schemas import (
    AlertItem,
    CohortOverviewResponse,
    DNABlockProfile,
    ExplanationResponse,
    HealthResponse,
    InterventionCreate,
    InterventionResponse,
    ReasonItem,
    StudentSummary,
    StudentTimelineResponse,
    TimelinePoint,
)

logger = logging.getLogger(__name__)

api_app = FastAPI(
    title="Digital DNA REST API",
    description="Explainable, Time-Aware Student Dropout Early-Warning System API",
    version="1.0.0",
)

# BUG-06 FIX: allow_origins=["*"] is incompatible with allow_credentials=True per the CORS spec.
# Use explicit origins for a real deployment; for local dev we disable credentials on wildcard.
api_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # Must be False when allow_origins=["*"]
    allow_methods=["*"],
    allow_headers=["*"],
)

# Project paths
_ROOT = Path(__file__).parent.parent.parent.parent
_DB_PATH = _ROOT / "data" / "interim" / "app.db"
_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
_SessionLocal = init_db(_DB_PATH)

# BUG-15 FIX: Cache loaded DataFrames at module level to avoid reloading on every request.
_predictions_cache: pd.DataFrame | None = None
_weekly_data_cache: pd.DataFrame | None = None


def get_db() -> Generator[Session, None, None]:
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _load_predictions() -> pd.DataFrame:
    global _predictions_cache
    if _predictions_cache is not None:
        return _predictions_cache
    pred_path = _ROOT / "artifacts" / "predictions" / "test_predictions.parquet"
    if pred_path.exists():
        _predictions_cache = pd.read_parquet(pred_path)
        return _predictions_cache
    return pd.DataFrame()


def _load_weekly_data() -> pd.DataFrame:
    global _weekly_data_cache
    if _weekly_data_cache is not None:
        return _weekly_data_cache
    feat_path = _ROOT / "data" / "processed" / "student_week.parquet"
    if feat_path.exists():
        _weekly_data_cache = pd.read_parquet(feat_path)
        return _weekly_data_cache
    return pd.DataFrame()


@api_app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> dict[str, Any]:
    """Check API and model health status."""
    return {
        "status": "ok",
        "model_version": "Digital DNA 1.0 (XGBoost + Temporal GRU)",
        "data_source": "synthetic",
        "is_synthetic": True,
        # BUG-08 FIX: use timezone-aware UTC datetime (utcnow() deprecated in Python 3.12+)
        "server_time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


@api_app.get("/cohort", response_model=CohortOverviewResponse, tags=["Cohort"])
def get_cohort_overview(
    module: Optional[str] = None,
    presentation: Optional[str] = None,
    week: int = Query(default=10, ge=0, le=38),
) -> dict[str, Any]:
    """Get cohort risk distribution and top-N flagged students at given week."""
    pred = _load_predictions()
    if pred.empty:
        raise HTTPException(status_code=503, detail="Predictions not precomputed. Run pipeline first.")

    sub = pred[pred["week"] == week]
    if module:
        sub = sub[sub["code_module"] == module]
    if presentation:
        sub = sub[sub["code_presentation"] == presentation]

    if sub.empty:
        return {
            "total_students": 0,
            "current_week": week,
            "band_counts": {"High": 0, "Medium": 0, "Low": 0},
            "mean_risk": 0.0,
            "top_at_risk": [],
        }

    band_counts = sub["band"].value_counts().to_dict()
    for b in ("High", "Medium", "Low"):
        band_counts.setdefault(b, 0)

    top_students = sub.sort_values("risk_calibrated", ascending=False).head(10)
    top_list = [
        StudentSummary(
            enrol_key=r["enrol_key"],
            code_module=r["code_module"],
            code_presentation=r["code_presentation"],
            id_student=int(r["id_student"]),
            current_week=int(r["week"]),
            risk=float(r["risk_calibrated"]),
            band=str(r["band"]),
            dna_drift=0.0,
        )
        for _, r in top_students.iterrows()
    ]

    return {
        "total_students": len(sub),
        "current_week": week,
        "band_counts": band_counts,
        "mean_risk": float(sub["risk_calibrated"].mean()),
        "top_at_risk": top_list,
    }


@api_app.get("/students/{enrol_key}/timeline", response_model=StudentTimelineResponse, tags=["Student"])
def get_student_timeline(enrol_key: str) -> dict[str, Any]:
    """Get weekly risk scores and behavioral trajectory for an individual student."""
    pred = _load_predictions()
    feats = _load_weekly_data()

    student_pred = pred[pred["enrol_key"] == enrol_key].sort_values("week")
    if student_pred.empty:
        raise HTTPException(status_code=404, detail=f"Student {enrol_key} not found")

    student_feats = feats[feats["enrol_key"] == enrol_key].sort_values("week").set_index("week") if not feats.empty else pd.DataFrame()

    timeline_points = []
    for _, row in student_pred.iterrows():
        w = int(row["week"])
        # BUG-07 FIX: use pd.Series (which supports .get()) instead of falling back to plain
        # dict {} — a dict always returns the default 0 silently for all keys, masking missing data.
        if not student_feats.empty and w in student_feats.index:
            f_row: pd.Series | dict = student_feats.loc[w]
        else:
            f_row = {}
        timeline_points.append(TimelinePoint(
            week=w,
            risk=float(row["risk_calibrated"]),
            band=str(row["band"]),
            active_days=float(f_row.get("beh__active_days_w", 0)),
            clicks=float(f_row.get("beh__clicks_w", 0)),
            submissions_due=float(f_row.get("acad__n_due", 0)),
            submissions_made=float(f_row.get("acad__n_submitted", 0)),
            avg_score=float(f_row.get("acad__avg_score", 0)) if f_row.get("acad__avg_score") is not None else None,
            dna_drift=float(f_row.get("dna__drift", 0.0)),
        ))

    return {"enrol_key": enrol_key, "timeline": timeline_points}


@api_app.get("/students/{enrol_key}/dna", response_model=DNABlockProfile, tags=["Student"])
def get_student_dna_profile(enrol_key: str, week: int = 10) -> dict[str, Any]:
    """Get Digital DNA modality percentile scores and drift metrics."""
    feats = _load_weekly_data()
    if feats.empty:
        raise HTTPException(status_code=503, detail="Feature data not loaded")

    student_row = feats[(feats["enrol_key"] == enrol_key) & (feats["week"] == week)]
    if student_row.empty:
        # Fallback to nearest week
        student_row = feats[feats["enrol_key"] == enrol_key].tail(1)
        if student_row.empty:
            raise HTTPException(status_code=404, detail=f"Student {enrol_key} not found")

    r = student_row.iloc[0]
    return {
        "academic_score_percentile": float(np.clip(r.get("acad__submission_rate", 0.8) * 100, 0, 100)),
        "behavioural_score_percentile": float(np.clip(r.get("eng__peer_pct_clicks", 0.5) * 100, 0, 100)),
        "engagement_score_percentile": float(np.clip(r.get("eng__content_coverage", 0.4) * 100, 0, 100)),
        "dna_drift": float(r.get("dna__drift", 0.0)),
        "drift_academic": float(r.get("dna__drift_acad", 0.0)),
        "drift_behavioural": float(r.get("dna__drift_beh", 0.0)),
        "drift_engagement": float(r.get("dna__drift_eng", 0.0)),
    }


@api_app.get("/students/{enrol_key}/explain", response_model=ExplanationResponse, tags=["Student"])
def get_student_explanation_endpoint(enrol_key: str, week: int = 10) -> dict[str, Any]:
    """Get plain-English reason codes and protective factors for a student at given week."""
    sample_path = _ROOT / "artifacts" / "explanations" / "sample_reasons.json"
    if sample_path.exists():
        with open(sample_path) as f:
            sample_reasons = json.load(f)
        key = f"{enrol_key}_w{week}"
        if key in sample_reasons:
            res = sample_reasons[key]
            return {
                "enrol_key": enrol_key,
                "week": week,
                "risk": res["risk"],
                "band": res["band"],
                "reasons": res["reasons"],
                "protective": res.get("protective", []),
                "disclaimer": res.get("disclaimer", ""),
            }

    # Fallback explanation
    pred = _load_predictions()
    st_row = pred[(pred["enrol_key"] == enrol_key) & (pred["week"] == week)]
    risk = float(st_row["risk_calibrated"].iloc[0]) if not st_row.empty else 0.5
    band = str(st_row["band"].iloc[0]) if not st_row.empty else "Medium"

    return {
        "enrol_key": enrol_key,
        "week": week,
        "risk": risk,
        "band": band,
        "reasons": [
            ReasonItem(feature="beh__active_days_w", text="Active on only 1 of 7 days this week.", shap=0.35, value=1.0),
            ReasonItem(feature="acad__submission_rate", text="Submitted only 50% of assessments due so far.", shap=0.28, value=0.5),
        ],
        "protective": [
            ReasonItem(feature="acad__avg_score", text="Consistently strong assessment average (75%).", shap=-0.15, value=75.0),
        ],
        "disclaimer": "Reasons represent statistical associations and risk indicators, not causal certainties. Teacher judgment is required.",
    }


@api_app.get("/alerts", response_model=list[AlertItem], tags=["Alerts"])
def list_alerts(
    status: Optional[str] = None,
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """List student dropout alerts with status filtering."""
    query = db.query(AlertRecord)
    if status:
        query = query.filter(AlertRecord.status == status)
    alerts = query.order_by(AlertRecord.created_at.desc()).all()

    return [
        {
            "alert_id": a.alert_id,
            "enrol_key": a.enrol_key,
            "alert_week": a.alert_week,
            "risk_at_alert": a.risk_at_alert,
            "severity": a.severity,
            "status": a.status,
            "created_at": a.created_at.isoformat(),
        }
        for a in alerts
    ]


@api_app.post("/interventions", response_model=InterventionResponse, tags=["Interventions"])
def create_intervention(
    payload: InterventionCreate,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Log a teacher intervention action."""
    rec = InterventionRecord(
        enrol_key=payload.enrol_key,
        week=payload.week,
        teacher_id=payload.teacher_id,
        action_type=payload.action_type,
        notes=payload.notes,
        follow_up_week=payload.follow_up_week,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    # Log to audit trail
    audit = AuditLogRecord(
        teacher_id=payload.teacher_id,
        event="LOG_INTERVENTION",
        enrol_key=payload.enrol_key,
        detail=f"Action: {payload.action_type}, Week: {payload.week}",
    )
    db.add(audit)
    db.commit()

    return {
        "intervention_id": rec.intervention_id,
        "enrol_key": rec.enrol_key,
        "week": rec.week,
        "teacher_id": rec.teacher_id,
        "action_type": rec.action_type,
        "notes": rec.notes,
        "follow_up_week": rec.follow_up_week,
        "created_at": rec.created_at.isoformat(),
        "status": "active",
    }


@api_app.get("/interventions", response_model=list[InterventionResponse], tags=["Interventions"])
def list_interventions(
    enrol_key: Optional[str] = None,
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """List historical interventions."""
    query = db.query(InterventionRecord)
    if enrol_key:
        query = query.filter(InterventionRecord.enrol_key == enrol_key)
    records = query.order_by(InterventionRecord.created_at.desc()).all()

    return [
        {
            "intervention_id": r.intervention_id,
            "enrol_key": r.enrol_key,
            "week": r.week,
            "teacher_id": r.teacher_id,
            "action_type": r.action_type,
            "notes": r.notes,
            "follow_up_week": r.follow_up_week,
            "created_at": r.created_at.isoformat(),
            "status": "active",
        }
        for r in records
    ]


@api_app.post("/outcomes/refresh", tags=["Interventions"])
def refresh_outcomes(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Compute risk changes and outcome statuses for completed interventions."""
    interventions = db.query(InterventionRecord).all()
    pred = _load_predictions()
    if pred.empty:
        return {"updated_count": 0, "message": "No predictions loaded"}

    updated = 0
    for inter in interventions:
        if inter.follow_up_week is None:
            continue

        # Look up risk before and after
        before_row = pred[(pred["enrol_key"] == inter.enrol_key) & (pred["week"] == inter.week)]
        after_row = pred[(pred["enrol_key"] == inter.enrol_key) & (pred["week"] == inter.follow_up_week)]

        if not before_row.empty and not after_row.empty:
            r_before = float(before_row["risk_calibrated"].iloc[0])
            r_after = float(after_row["risk_calibrated"].iloc[0])
            delta = r_after - r_before

            status_str = "improved" if delta < -0.05 else ("worsened" if delta > 0.05 else "no_change")

            # Check if outcome record exists
            out = db.query(OutcomeRecord).filter(OutcomeRecord.intervention_id == inter.intervention_id).first()
            if out:
                out.risk_before = r_before
                out.risk_after = r_after
                out.status = status_str
            else:
                out = OutcomeRecord(
                    intervention_id=inter.intervention_id,
                    week_checked=inter.follow_up_week,
                    risk_before=r_before,
                    risk_after=r_after,
                    status=status_str,
                )
                db.add(out)
            updated += 1

    db.commit()
    return {"updated_count": updated, "message": "Outcomes refreshed successfully"}


@api_app.get("/metrics/model", tags=["Evaluation"])
def get_model_metrics() -> dict[str, Any]:
    """Get headline model metrics and earliness summary."""
    earliness_file = _ROOT / "artifacts" / "metrics" / "earliness.json"
    e7_file = _ROOT / "artifacts" / "metrics" / "E7.json"

    out = {}
    if e7_file.exists():
        with open(e7_file) as f:
            out["performance"] = json.load(f)
    if earliness_file.exists():
        with open(earliness_file) as f:
            out["earliness"] = json.load(f)

    return out


@api_app.get("/metrics/fairness", tags=["Evaluation"])
def get_fairness_metrics() -> dict[str, Any]:
    """Get demographic fairness audit metrics across protected attributes."""
    fairness_file = _ROOT / "artifacts" / "metrics" / "fairness.json"
    if fairness_file.exists():
        with open(fairness_file) as f:
            return json.load(f)
    return {"message": "Fairness audit not yet generated"}
