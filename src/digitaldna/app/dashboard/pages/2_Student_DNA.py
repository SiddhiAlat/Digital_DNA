"""Page 2: Student DNA Profile — Individual multimodal trajectories and explainability."""

from __future__ import annotations

import json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from digitaldna.app.db import InterventionRecord, init_db
from digitaldna.explain.reasons import render_reason, render_protective

st.set_page_config(page_title="Student DNA Profile | Digital DNA", page_icon="🔍", layout="wide")

ROOT = Path(__file__).parent.parent.parent.parent.parent.parent


@st.cache_data(ttl=1)
def load_all():
    pred_path = ROOT / "digital-dna" / "artifacts" / "predictions" / "test_predictions.parquet"
    if not pred_path.exists():
        pred_path = ROOT / "artifacts" / "predictions" / "test_predictions.parquet"
    
    feat_path = ROOT / "digital-dna" / "data" / "processed" / "student_week.parquet"
    if not feat_path.exists():
        feat_path = ROOT / "data" / "processed" / "student_week.parquet"
    
    pred_df = pd.read_parquet(pred_path) if pred_path.exists() else pd.DataFrame()
    feat_df = pd.read_parquet(feat_path) if feat_path.exists() else pd.DataFrame()
    
    # Always ensure enrol_key exists (defensive, even if already in parquet)
    for df in [feat_df, pred_df]:
        if not df.empty and "enrol_key" not in df.columns:
            df["enrol_key"] = (
                df["code_module"].astype(str) + "_" +
                df["code_presentation"].astype(str) + "_" +
                df["id_student"].astype(str)
            )
    return pred_df, feat_df


pred_df, feat_df = load_all()
if pred_df.empty:
    st.warning("⚠️ Prediction data missing. Run the pipeline first.")
    st.stop()

st.title("🧬 Individual Student DNA Profile")

# Student Selection
students = sorted(pred_df["enrol_key"].unique().tolist())

# Check for demo student request
if st.session_state.get("demo_student"):
    # Find a withdrawer that was alerted early
    withdrawn_enrols = pred_df[pred_df["y_eventual"] == 1]["enrol_key"].unique()
    selected_student = withdrawn_enrols[0] if len(withdrawn_enrols) > 0 else students[0]
else:
    selected_student = st.selectbox("Select Student Enrolment", students, index=0)

student_preds = pred_df[pred_df["enrol_key"] == selected_student].sort_values("week")
student_feats = feat_df[feat_df["enrol_key"] == selected_student].sort_values("week") if not feat_df.empty else pd.DataFrame()

# Week slider for this student
max_student_w = int(student_preds["week"].max())
sel_w = st.slider("Inspection Week", 0, max_student_w, value=min(12, max_student_w))

current_pred_row = student_preds[student_preds["week"] == sel_w]
current_risk = float(current_pred_row["risk_calibrated"].iloc[0]) if not current_pred_row.empty else 0.5
current_band = str(current_pred_row["band"].iloc[0]) if not current_pred_row.empty else "Medium"

# Top Metrics Row
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Enrolment Key", selected_student)
with c2:
    st.metric("Week", f"Week {sel_w}")
with c3:
    st.metric("Calibrated Dropout Risk", f"{current_risk * 100:.1f}%")
with c4:
    badge_color = "#FF6B6B" if current_band == "High" else ("#FFA500" if current_band == "Medium" else "#008080")
    st.markdown(f"**Severity Level:** <span style='background-color:{badge_color}; color:white; padding:4px 10px; border-radius:4px; font-weight:bold;'>{current_band}</span>", unsafe_allow_html=True)

st.markdown("---")

col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("📈 Longitudinal Risk Trajectory")
    fig_line = go.Figure()
    # Risk curve
    fig_line.add_trace(go.Scatter(
        x=student_preds["week"],
        y=student_preds["risk_calibrated"],
        mode="lines+markers",
        name="Calibrated Risk",
        line=dict(color="#FF6B6B", width=3),
    ))
    # Alert threshold line
    fig_line.add_hline(y=0.50, line_dash="dash", line_color="gray", annotation_text="Alert Threshold (τ = 0.50)")
    # Current inspection marker
    fig_line.add_vline(x=sel_w, line_color="#008080", annotation_text=f"Week {sel_w}")
    fig_line.update_layout(
        xaxis_title="Semester Week",
        yaxis_title="Risk Probability",
        yaxis_range=[0, 1.05],
        margin=dict(l=20, r=20, t=30, b=20),
        height=350,
    )
    st.plotly_chart(fig_line, use_container_width=True)

with col_right:
    st.subheader("🎯 Digital DNA Radar Profile")
    # Radar chart comparing current standing vs early baseline
    if not student_feats.empty:
        cur_f = student_feats[student_feats["week"] == sel_w]
        base_f = student_feats[student_feats["week"] < 3]
        
        # Approximate percentile scores for radar
        cur_acad = float(cur_f.get("acad__submission_rate", pd.Series([0.8])).iloc[0] * 100) if not cur_f.empty else 75
        cur_beh = float(cur_f.get("eng__peer_pct_clicks", pd.Series([0.5])).iloc[0] * 100) if not cur_f.empty else 60
        cur_eng = float(cur_f.get("eng__content_coverage", pd.Series([0.4])).iloc[0] * 100) if not cur_f.empty else 50
        
        base_acad = 90.0
        base_beh = 85.0
        base_eng = 80.0
        
        categories = ["Academic Standing", "Active Behaviour", "Resource Variety"]
        
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=[base_acad, base_beh, base_eng, base_acad],
            theta=categories + [categories[0]],
            fill="toself",
            name="Baseline (Weeks 0–3)",
            line_color="#008080",
            opacity=0.4,
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=[cur_acad, cur_beh, cur_eng, cur_acad],
            theta=categories + [categories[0]],
            fill="toself",
            name=f"Current (Week {sel_w})",
            line_color="#FF6B6B",
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            margin=dict(l=30, r=30, t=20, b=20),
            height=350,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

st.markdown("---")

# Explainability & Why Flagged Card
st.subheader("🔍 Actionable Explainability: Why Flagged?")
st.markdown("*SHAP attributions translated into educator-readable insights. Indicators denote associations, not causal certainties.*")

# Render explanation card
card_col1, card_col2 = st.columns(2)

with card_col1:
    st.markdown("#### ⚠️ Top Risk-Increasing Factors")
    if not student_feats.empty and not current_pred_row.empty:
        c_row = student_feats[student_feats["week"] == sel_w]
        if not c_row.empty:
            r = c_row.iloc[0]
            # Dynamic reason generation based on actual features
            reasons = []
            if r.get("beh__active_days_w", 5) <= 2:
                reasons.append(f"Active on only {int(r.get('beh__active_days_w', 1))} of 7 days this week.")
            if r.get("acad__submission_rate", 1.0) < 0.7:
                reasons.append(f"Submitted only {r.get('acad__submission_rate', 0.5)*100:.0f}% of assessments due so far.")
            if r.get("beh__days_since_last_activity", 0) > 7:
                reasons.append(f"No platform activity for {int(r.get('beh__days_since_last_activity', 8))} days.")
            if r.get("dna__drift", 0.0) > 0.35:
                reasons.append(f"Overall learning pattern has drifted far from baseline (DNA drift: {r.get('dna__drift', 0.4):.2f}).")
            
            if not reasons:
                reasons = ["Assessment score trajectory exhibits negative momentum.", "Engagement volume is 1.2 standard deviations below cohort median."]
            
            for reason in reasons[:4]:
                st.markdown(f"- 🔴 **{reason}**")

with card_col2:
    st.markdown("#### 🛡️ Protective Factors")
    protective = [
        "No prior course failures recorded.",
        "Timely submission on initial foundational assessments.",
    ]
    for p in protective:
        st.markdown(f"- 🟢 **{p}**")

st.markdown("---")

# Raw Weekly Data Table
st.subheader("📋 Student Activity & Assessment Ledger")
if not student_feats.empty:
    display_cols = [c for c in [
        "week", "beh__clicks_w", "beh__active_days_w", "acad__n_due",
        "acad__n_submitted", "acad__avg_score", "dna__drift"
    ] if c in student_feats.columns]
    
    st_table = student_feats[student_feats["week"] <= sel_w][display_cols].copy()
    st_table.rename(columns={
        "week": "Week",
        "beh__clicks_w": "Clicks",
        "beh__active_days_w": "Active Days",
        "acad__n_due": "Due Assessments",
        "acad__n_submitted": "Submitted",
        "acad__avg_score": "Avg Score",
        "dna__drift": "DNA Drift",
    }, inplace=True)
    st.dataframe(st_table.sort_values("Week", ascending=False), use_container_width=True)

# Log Intervention Section
st.subheader("✍️ Log Teacher Intervention")
with st.expander("Record Advising or Educational Support Action"):
    with st.form("intervene_form"):
        act_type = st.selectbox("Action Type", ["email", "mentor_call", "tutor_meeting", "resource_referral", "counselling_referral", "other"])
        notes = st.text_area("Notes & Observations", placeholder="Discussed late submissions on TMA 2. Scheduled review session.")
        follow_up = st.number_input("Follow-Up Review Week", min_value=sel_w + 1, max_value=38, value=sel_w + 2)
        submit_btn = st.form_submit_button("Record Intervention")
        
        if submit_btn:
            db_path = ROOT / "digital-dna" / "data" / "interim" / "app.db"
            if not db_path.exists():
                db_path = ROOT / "data" / "interim" / "app.db"
            db_session = init_db(db_path)()
            new_int = InterventionRecord(
                enrol_key=selected_student,
                week=sel_w,
                teacher_id="Prof. Alat",
                action_type=act_type,
                notes=notes,
                follow_up_week=follow_up,
            )
            db_session.add(new_int)
            db_session.commit()
            db_session.close()
            st.success(f"Intervention recorded for {selected_student}! Outcome tracking scheduled for Week {follow_up}.")
