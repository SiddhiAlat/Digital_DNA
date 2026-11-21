"""Page 1: Cohort Overview — Semester-wide risk transitions and cohort dynamics."""

from __future__ import annotations

from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Cohort Overview | Digital DNA", page_icon="📊", layout="wide")

ROOT = Path(__file__).parent.parent.parent.parent.parent.parent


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


st.title("📊 Cohort Overview")
st.markdown("Track semester-wide risk trends, student cohort distributions, and primary risk driver patterns.")

df = load_data()
if df.empty:
    st.warning("⚠️ No prediction data available. Please run the model pipeline first.")
    st.stop()

# Filters
col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    modules = ["All"] + sorted(df["code_module"].unique().tolist())
    sel_mod = st.selectbox("Course Module", modules)
with col_f2:
    presentations = ["All"] + sorted(df["code_presentation"].unique().tolist())
    sel_pres = st.selectbox("Presentation", presentations)
with col_f3:
    max_w = int(df["week"].max())
    cur_week = st.slider("Week Filter", min_value=0, max_value=max_w, value=min(12, max_w))

sub_df = df.copy()
if sel_mod != "All":
    sub_df = sub_df[sub_df["code_module"] == sel_mod]
if sel_pres != "All":
    sub_df = sub_df[sub_df["code_presentation"] == sel_pres]

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Risk Band Trajectory Over Semester Weeks")
    # Stacked area chart of risk bands by week up to current week
    w_df = sub_df[sub_df["week"] <= cur_week]
    band_counts = w_df.groupby(["week", "band"]).size().reset_index(name="count")
    
    color_map = {"Low": "#008080", "Medium": "#FFA500", "High": "#FF6B6B"}
    fig_area = px.area(
        band_counts,
        x="week",
        y="count",
        color="band",
        color_discrete_map=color_map,
        labels={"week": "Semester Week", "count": "Number of Students", "band": "Risk Level"},
    )
    fig_area.update_layout(margin=dict(l=20, r=20, t=30, b=20), height=380)
    st.plotly_chart(fig_area, use_container_width=True)

with col_right:
    st.subheader(f"Risk Score Distribution (Week {cur_week})")
    cur_data = sub_df[sub_df["week"] == cur_week]
    if not cur_data.empty:
        fig_hist = px.histogram(
            cur_data,
            x="risk_calibrated",
            color="band",
            color_discrete_map=color_map,
            nbins=20,
            labels={"risk_calibrated": "Calibrated Dropout Risk Probability", "band": "Risk Level"},
        )
        fig_hist.update_layout(margin=dict(l=20, r=20, t=30, b=20), height=380)
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("No records for this selected week.")

st.markdown("---")

# Student Risk Heatmap across weeks
st.subheader("Student Longitudinal Risk Matrix")
st.markdown("Top students sorted by cumulative disengagement risk. Visualizes risk emergence and drift over time.")

top_enrols = (
    cur_data.sort_values("risk_calibrated", ascending=False)["enrol_key"].head(20).tolist()
    if not cur_data.empty else []
)

if top_enrols:
    heat_df = sub_df[sub_df["enrol_key"].isin(top_enrols) & (sub_df["week"] <= cur_week)]
    piv = heat_df.pivot(index="enrol_key", columns="week", values="risk_calibrated").fillna(0.0)
    
    fig_heat = px.imshow(
        piv,
        labels=dict(x="Week", y="Student Enrolment", color="Risk Probability"),
        color_continuous_scale=[[0, "#008080"], [0.4, "#FFA500"], [1.0, "#FF6B6B"]],
        aspect="auto",
    )
    fig_heat.update_layout(height=420)
    st.plotly_chart(fig_heat, use_container_width=True)
else:
    st.info("No students flagged in this filter window.")
