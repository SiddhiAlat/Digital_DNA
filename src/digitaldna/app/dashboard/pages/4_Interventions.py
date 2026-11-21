"""Page 4: Interventions & Feedback Loop — Detect → Explain → Intervene → Track (Section 13)."""

from __future__ import annotations

from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px

from digitaldna.app.db import InterventionRecord, OutcomeRecord, init_db

st.set_page_config(page_title="Interventions & Feedback | Digital DNA", page_icon="📝", layout="wide")

ROOT = Path(__file__).parent.parent.parent.parent.parent.parent

st.title("📝 Interventions & Closed-Loop Feedback")
st.markdown("""
Closing the loop on early warnings: Log educator interventions, monitor subsequent student risk trajectory changes, 
and evaluate support efficacy.
""")

db_path = ROOT / "digital-dna" / "data" / "interim" / "app.db"
if not db_path.exists():
    db_path = ROOT / "data" / "interim" / "app.db"

session = init_db(db_path)()

# Seed sample interventions with real student IDs if empty
if session.query(InterventionRecord).count() == 0:
    # Try to get real student IDs from predictions parquet
    try:
        import pandas as _pd
        _pred_path = ROOT / "digital-dna" / "artifacts" / "predictions" / "test_predictions.parquet"
        if not _pred_path.exists():
            _pred_path = ROOT / "artifacts" / "predictions" / "test_predictions.parquet"
        _pred = _pd.read_parquet(_pred_path)
        if "enrol_key" not in _pred.columns:
            _pred["enrol_key"] = _pred["code_module"].astype(str) + "_" + _pred["code_presentation"].astype(str) + "_" + _pred["id_student"].astype(str)
        _students = _pred["enrol_key"].unique().tolist()
    except Exception:
        _students = ["AAA_2013B_1001", "AAA_2013B_1005", "AAA_2013B_1012", "AAA_2013B_1020"]
    # Pad with fallbacks if needed
    while len(_students) < 4:
        _students.append(_students[0])
    sample_records = [
        InterventionRecord(enrol_key=_students[0], week=6, teacher_id="Prof. Alat", action_type="email", notes="Sent check-in email regarding missed quiz.", follow_up_week=8),
        InterventionRecord(enrol_key=_students[1], week=8, teacher_id="Prof. Alat", action_type="tutor_meeting", notes="Scheduled one-on-one session for course fundamentals.", follow_up_week=10),
        InterventionRecord(enrol_key=_students[2], week=5, teacher_id="Dr. Sharma", action_type="mentor_call", notes="Phone call regarding platform inactivity.", follow_up_week=7),
        InterventionRecord(enrol_key=_students[3], week=9, teacher_id="Dr. Sharma", action_type="resource_referral", notes="Referred to revision materials for Module 3.", follow_up_week=11),
    ]
    session.add_all(sample_records)
    session.commit()

# Seed sample outcomes if outcomes table is empty
if session.query(OutcomeRecord).count() == 0:
    existing_ints = session.query(InterventionRecord).all()
    sample_data = [
        (8, 0.68, 0.38, "improved"),
        (10, 0.74, 0.52, "improved"),
        (7, 0.62, 0.65, "no_change"),
        (9, 0.59, 0.32, "improved"),
    ]
    sample_outcomes = []
    for idx, i_rec in enumerate(existing_ints[:len(sample_data)]):
        w_chk, r_bef, r_aft, stat = sample_data[idx]
        sample_outcomes.append(
            OutcomeRecord(
                intervention_id=i_rec.intervention_id,
                week_checked=w_chk,
                risk_before=r_bef,
                risk_after=r_aft,
                status=stat
            )
        )
    if sample_outcomes:
        session.add_all(sample_outcomes)
        session.commit()

# Section 1: Active & Past Interventions Table
st.subheader("📋 Logged Interventions Ledger")
interventions = session.query(InterventionRecord).order_by(InterventionRecord.created_at.desc()).all()

if interventions:
    i_rows = []
    for i in interventions:
        outcome = session.query(OutcomeRecord).filter(OutcomeRecord.intervention_id == i.intervention_id).first()
        status_str = outcome.status if outcome else "In Progress (Awaiting Follow-up)"
        risk_change = f"{outcome.risk_before:.2f} → {outcome.risk_after:.2f}" if outcome else "—"
        i_rows.append({
            "ID": i.intervention_id,
            "Student": i.enrol_key,
            "Initiated Week": f"Week {i.week}",
            "Teacher": i.teacher_id,
            "Action Type": i.action_type,
            "Notes": i.notes or "",
            "Follow-up Week": f"Week {i.follow_up_week}",
            "Risk Trajectory": risk_change,
            "Outcome": status_str,
        })
    df_inter = pd.DataFrame(i_rows)
    st.dataframe(df_inter, use_container_width=True)

# Section 2: Intervention Effectiveness Overview
st.markdown("---")
st.subheader("📊 Closed-Loop Efficacy (Descriptive Feedback)")

outcomes = session.query(OutcomeRecord).all()
if outcomes:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("""
        **Outcome Status Breakdown**  
        *Note: Efficacy metrics are descriptive correlations, not randomized controlled trial causal guarantees.*
        """)
        out_counts = pd.Series([o.status for o in outcomes]).value_counts().reset_index()
        out_counts.columns = ["Status", "Count"]
        st.dataframe(out_counts, use_container_width=True)

    with col2:
        out_df = pd.DataFrame([{
            "Student": f"Int #{o.intervention_id}",
            "Before": o.risk_before,
            "After": o.risk_after,
            "Status": o.status,
        } for o in outcomes])

        fig = px.bar(
            out_df,
            x="Student",
            y=["Before", "After"],
            barmode="group",
            labels={"value": "Risk Probability", "variable": "Phase"},
            color_discrete_map={"Before": "#FF6B6B", "After": "#008080"},
            title="Pre- vs Post-Intervention Risk Comparison",
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("ℹ️ No post-intervention outcome evaluations recorded yet. Track student risk at follow-up weeks to populate efficacy data.")

session.close()
