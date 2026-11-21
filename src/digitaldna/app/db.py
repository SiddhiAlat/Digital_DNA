"""SQLAlchemy database models for interventions, alerts, audit log, and outcomes (Section 12.1)."""

from __future__ import annotations

import datetime
from pathlib import Path

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()

# BUG-08 FIX: Use timezone-aware UTC datetime factory instead of deprecated utcnow().
def _utcnow() -> datetime.datetime:
    """Return current UTC time as a timezone-aware datetime (Python 3.12+ safe)."""
    return datetime.datetime.now(datetime.timezone.utc)


class StudentCache(Base):
    __tablename__ = "students_cache"

    enrol_key = Column(String(64), primary_key=True)
    code_module = Column(String(16), nullable=False)
    code_presentation = Column(String(16), nullable=False)
    id_student = Column(Integer, nullable=False)
    final_result_known = Column(Boolean, default=False)


class AlertRecord(Base):
    __tablename__ = "alerts"

    alert_id = Column(Integer, primary_key=True, autoincrement=True)
    enrol_key = Column(String(64), nullable=False, index=True)
    alert_week = Column(Integer, nullable=False)
    risk_at_alert = Column(Float, nullable=False)
    severity = Column(String(16), nullable=False)  # 'Low', 'Medium', 'High'
    status = Column(String(16), default="open")  # 'open', 'reviewed', 'closed'
    created_at = Column(DateTime, default=_utcnow)


class InterventionRecord(Base):
    __tablename__ = "interventions"

    intervention_id = Column(Integer, primary_key=True, autoincrement=True)
    enrol_key = Column(String(64), nullable=False, index=True)
    week = Column(Integer, nullable=False)
    teacher_id = Column(String(64), nullable=False)
    action_type = Column(String(32), nullable=False)  # 'email', 'mentor_call', 'tutor_meeting', 'resource_referral', 'counselling_referral', 'other'
    notes = Column(Text, nullable=True)
    follow_up_week = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    outcomes = relationship("OutcomeRecord", back_populates="intervention", cascade="all, delete-orphan")


class OutcomeRecord(Base):
    __tablename__ = "outcomes"

    outcome_id = Column(Integer, primary_key=True, autoincrement=True)
    intervention_id = Column(Integer, ForeignKey("interventions.intervention_id"), nullable=False)
    week_checked = Column(Integer, nullable=False)
    risk_before = Column(Float, nullable=False)
    risk_after = Column(Float, nullable=False)
    activity_change = Column(Float, nullable=True)
    status = Column(String(16), nullable=False)  # 'improved', 'no_change', 'worsened'

    intervention = relationship("InterventionRecord", back_populates="outcomes")


class AuditLogRecord(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(DateTime, default=_utcnow)
    teacher_id = Column(String(64), nullable=False)
    event = Column(String(64), nullable=False)
    enrol_key = Column(String(64), nullable=True)
    detail = Column(Text, nullable=True)


def get_db_engine(db_path: Path | str):
    """Create SQLite engine."""
    db_url = f"sqlite:///{Path(db_path).resolve()}"
    return create_engine(db_url, connect_args={"check_same_thread": False})


def init_db(db_path: Path | str) -> sessionmaker:
    """Initialize SQLite database and create tables."""
    engine = get_db_engine(db_path)
    Base.metadata.create_all(bind=engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)
