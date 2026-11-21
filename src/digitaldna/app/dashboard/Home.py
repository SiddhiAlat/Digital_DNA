"""Digital DNA Teacher Dashboard — Streamlit Entry Point (Home)."""

from __future__ import annotations

from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Digital DNA — Dropout Early Warning",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for calm, professional styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #008080;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .notice-box {
        background-color: #e8f4f8;
        border-radius: 8px;
        padding: 14px 18px;
        border: 1px solid #bce8f1;
        color: #1b5065;
        margin-bottom: 20px;
    }
    .badge-high { background-color: #FF6B6B; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; }
    .badge-med { background-color: #FFA500; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; }
    .badge-low { background-color: #008080; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).parent.parent.parent.parent.parent


@st.cache_data(ttl=1)
def load_data():
    pred_path = ROOT / "digital-dna" / "artifacts" / "predictions" / "test_predictions.parquet"
    if not pred_path.exists():
        pred_path = ROOT / "artifacts" / "predictions" / "test_predictions.parquet"
    if pred_path.exists():
        df = pd.read_parquet(pred_path)
        if not df.empty and "enrol_key" not in df.columns:
            df["enrol_key"] = df["code_module"].astype(str) + "_" + df["code_presentation"].astype(str) + "_" + df["id_student"].astype(str)
        return df
    return pd.DataFrame()


# Sidebar controls
st.sidebar.title("🧬 Digital DNA")
st.sidebar.markdown("**Early-Warning System**")

# Data banner
st.sidebar.warning("⚠️ **SYNTHETIC DATA MODE**\n\nGenerated for offline verification & seminar presentation.")

# Teacher handle
teacher_name = st.sidebar.selectbox("Teacher Profile", ["Prof. Alat (Instructor)", "Dr. Sharma (Head of Dept)", "Counselor Jane"])

# Replay week slider
pred_df = load_data()
max_w = int(pred_df["week"].max()) if not pred_df.empty else 30
current_week = st.sidebar.slider("📅 Semester Week (Time-Replay)", min_value=0, max_value=max_w, value=min(10, max_w))

st.sidebar.markdown("---")
st.sidebar.info("""
**Seminar Project**  
*Dept. of Computer Engineering*  
FrCRCE, Mumbai  
Author: Siddhi Alat
""")

# Main Page Header
st.title("Digital DNA: Student Dropout Early-Warning System")
st.markdown("##### *Explainable, Time-Aware Multimodal Disengagement & Risk Detection*")

# Human-in-the-Loop Callout Notice
st.markdown("""
<div class="notice-box">
    <strong>🛡️ Teacher Decides Principle:</strong> The Digital DNA system is an educator-support tool. It flags probabilistic dropout risk and translates subtle learning pattern shifts into plain-English reasons. <strong>The system never takes automated administrative or punitive actions.</strong> Interventions are always human-initiated and teacher-guided.
</div>
""", unsafe_allow_html=True)

# Overview & Metrics at current week
if pred_df.empty:
    st.info("ℹ️ Test predictions not found yet. Run the pipeline using: `python -m digitaldna.cli all --debug`")
else:
    # Filter up to current_week (time-replay safe)
    week_pred = pred_df[pred_df["week"] == current_week]
    
    # Filter by Teacher Profile
    if "Prof. Alat" in teacher_name:
        week_pred = week_pred[week_pred["code_module"] == "AAA"]
    elif "Counselor Jane" in teacher_name:
        week_pred = week_pred[week_pred["code_module"] == "BBB"]
    # Dr. Sharma (Head of Dept) oversees all modules department-wide
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Monitored Students", f"{len(week_pred):,}")
    with col2:
        n_high = int((week_pred["band"] == "High").sum())
        st.metric("High Risk Flags", f"{n_high}", delta=f"{n_high/max(1, len(week_pred))*100:.1f}%", delta_color="inverse")
    with col3:
        n_med = int((week_pred["band"] == "Medium").sum())
        st.metric("Medium Risk Flags", f"{n_med}")
    with col4:
        n_low = int((week_pred["band"] == "Low").sum())
        st.metric("Low Risk (On Track)", f"{n_low}")

st.markdown("---")

# Quick Navigation & Project Architecture
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("System Workflow: Detect → Explain → Intervene → Track")
    st.markdown("""
    1. **Weekly Data Fusion (Digital DNA):** Every week, academic scores, virtual learning click volume, streak changes, and engagement variety are consolidated into a unified profile.
    2. **Longitudinal Temporal Risk Modeling:** Unidirectional causal GRU network + XGBoost detect disengagement trajectories weeks before formal withdrawal occurs.
    3. **Plain-English Actionable Explanations:** SHAP attributions are converted into readable reason codes (e.g., *"Online activity down 65% compared to prior 2 weeks"*).
    4. **Intervention Feedback Loop:** Teachers log actions (advising, tutor sessions) and the platform tracks subsequent risk improvements over subsequent weeks.
    """)

    st.subheader("Interactive Pages")
    st.markdown("""
    - 📊 **1. Cohort Overview:** Semester-wide risk transitions, cohort heatmap, and signal group breakdown.
    - 🔍 **2. Student DNA:** Individual student radar profile, DNA drift index, weekly trajectory, and reason codes.
    - 🚨 **3. Alert Queue:** Active alerts prioritized by risk severity and alert lead time.
    - 📝 **4. Interventions & Tracker:** Log educational support actions and track student outcome trajectories.
    - 📈 **5. Model & Fairness Audit:** Quantitative benchmark metrics, earliness recall curves, and demographic fairness audit.
    - ⚖️ **6. Ethics & DPDP Act:** Data minimisation, consent, and ethical safeguards under the Indian DPDP Act 2023.
    """)

with col_right:
    st.subheader("💡 Quick Demo Case Study")
    st.markdown("""
    Want to view how an at-risk student is flagged **5 weeks before withdrawal**?
    """)
    if st.button("🚀 Load Walkthrough Case Study"):
        st.session_state["demo_student"] = True
        st.success("Case study activated! Navigate to **2 Student DNA** from the sidebar to inspect the student's early-warning trajectory.")
    
    st.markdown("---")
    st.markdown("### Signal Modalities")
    st.markdown("""
    - 📚 **Academic:** Submission timeliness, score slopes, missed quizzes.
    - 💻 **Behavioural:** Logins, inactivity streaks, daily click volume.
    - 🤝 **Engagement:** Forum collaboration, resource mix, peer standing.
    - 🧬 **DNA Drift:** Cosine distance of student's current vector from their own early baseline.
    """)
