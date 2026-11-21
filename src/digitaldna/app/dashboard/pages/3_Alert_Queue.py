"""Page 3: Alert Queue — Active early-warning flags for educator review."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from digitaldna.app.db import AlertRecord, init_db

st.set_page_config(page_title="Alert Queue | Digital DNA", page_icon="🚨", layout="wide")

ROOT = Path(__file__).parent.parent.parent.parent.parent.parent


@st.cache_data(ttl=1)
def load_predictions():
    pred_path = ROOT / "digital-dna" / "artifacts" / "predictions" / "test_predictions.parquet"
    if not pred_path.exists():
        pred_path = ROOT / "artifacts" / "predictions" / "test_predictions.parquet"
    if pred_path.exists():
        df = pd.read_parquet(pred_path)
        if not df.empty and "enrol_key" not in df.columns:
            df["enrol_key"] = df["code_module"].astype(str) + "_" + df["code_presentation"].astype(str) + "_" + df["id_student"].astype(str)
        return df
    return pd.DataFrame()


st.title("🚨 At-Risk Student Alert Queue")
st.markdown("Prioritized list of students triggering consecutive-week disengagement thresholds.")

df = load_predictions()
if df.empty:
    st.warning("⚠️ No prediction data available.")
    st.stop()

# Generate or load active alerts
db_path = ROOT / "digital-dna" / "data" / "interim" / "app.db"
if not db_path.exists():
    db_path = ROOT / "data" / "interim" / "app.db"

session = init_db(db_path)()

# Populate alerts if table is empty
if session.query(AlertRecord).count() == 0:
    high_risk = df[df["band"] == "High"].groupby("enrol_key").first().reset_index()
    for _, r in high_risk.head(25).iterrows():
        alert = AlertRecord(
            enrol_key=r["enrol_key"],
            alert_week=int(r["week"]),
            risk_at_alert=float(r["risk_calibrated"]),
            severity=str(r["band"]),
            status="open",
        )
        session.add(alert)
    session.commit()

# Filter by alert status
col1, col2 = st.columns([1, 3])
with col1:
    filter_status = st.selectbox("Status Filter", ["All", "open", "reviewed", "closed"])

query = session.query(AlertRecord)
if filter_status != "All":
    query = query.filter(AlertRecord.status == filter_status)
alerts = query.order_by(AlertRecord.risk_at_alert.desc()).all()

st.subheader(f"Active Queue ({len(alerts)} items)")

if alerts:
    alert_rows = []
    for a in alerts:
        alert_rows.append({
            "Alert ID": a.alert_id,
            "Enrolment Key": a.enrol_key,
            "Trigger Week": f"Week {a.alert_week}",
            "Risk Probability": f"{a.risk_at_alert * 100:.1f}%",
            "Severity": a.severity,
            "Status": a.status,
            "Timestamp": a.created_at.strftime("%Y-%m-%d %H:%M"),
        })
    alert_table = pd.DataFrame(alert_rows)
    st.dataframe(alert_table, use_container_width=True)

    # Action panel
    st.markdown("---")
    st.subheader("Manage Alert Status")
    with st.form("alert_manage"):
        sel_id = st.selectbox("Select Alert ID", [a.alert_id for a in alerts])
        new_status = st.selectbox("Update Status", ["reviewed", "closed", "open"])
        if st.form_submit_button("Update Status"):
            target_alert = session.query(AlertRecord).filter(AlertRecord.alert_id == sel_id).first()
            if target_alert:
                target_alert.status = new_status
                session.commit()
                st.success(f"Alert #{sel_id} updated to '{new_status}'!")
                st.rerun()
else:
    st.success("🎉 No active alerts in this category.")

session.close()
