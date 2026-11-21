"""Page 6: About & Ethics — Governance, DPDP Act 2023, and Responsible AI (Section 14)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="About & Ethics | Digital DNA", page_icon="⚖️", layout="wide")

st.title("⚖️ Ethical Governance & DPDP Act 2023 Alignment")
st.markdown("##### *Principles of Responsible Learning Analytics & Student Rights*")

st.markdown("""
### 1. Project Background
- **Origin:** Literature-review seminar *"Digital DNA: A Literature Review of Student Disengagement & Dropout Risk Detection"* (Siddhi Alat, FrCRCE, Dept. of Computer Engineering).
- **Core Motivation:** Bridging the seven critical literature gaps: moving from fragmented, post-hoc snapshot models to explainable, longitudinal multimodal early warning with actionable closed-loop intervention feedback.

---

### 2. Core Ethical Principles

#### 🛡️ Support, Never Punish
The Digital DNA platform exists strictly to offer proactive educational support (peer mentoring, tutor hours, emotional check-ins). It must **never** be used for automated grade penalties, scholarship revocation, or disciplinary action.

#### 👁️ Human-in-the-Loop Supremacy
Predictions are advisory. Teachers and counselors retain final decision-making power on whether, when, and how to reach out to a student.

#### 📉 Data Minimisation & Exclusion of Intrusive Modalities
While several literature works survey facial emotion tracking and biometric surveillance, **Digital DNA deliberately excludes webcams, microphone audio, keystroke dynamics, and personal social media feeds.** We rely exclusively on course-relevant LMS learning traces (assessments, clicks, forum interactions).

---

### 3. India's Digital Personal Data Protection Act, 2023 (DPDP Act) Alignment
The platform integrates the following privacy-by-design provisions:

| DPDP Principle | Implementation in Digital DNA |
|---|---|
| **Lawful Purpose & Notice** | Students are informed at course orientation that LMS usage patterns are analysed to provide proactive learning assistance. |
| **Data Minimisation** | Only coarse interaction logs are recorded; raw IP addresses and unhashed personal identifiers are omitted. |
| **Access Control & Privacy** | Risk scores and SHAP reason codes are visible **only to authorized educators**; scores are not displayed to peers. |
| **Audit Logging** | Every view of an individual student's profile is logged in `audit_log` with timestamp and educator ID. |
| **Storage Limitation** | Predictive logs are archived or pseudonymised upon course completion. |

---

### 4. Critical Academic Limitations
1. **Distance vs. In-Person Learning:** OULAD reflects UK Open University distance-education students. Behavioral click thresholds will differ in an Indian blended or offline engineering college setting.
2. **Correlation vs. Causation:** SHAP reason codes highlight statistical associations. Low platform clicks indicate disengagement, but external causes (illness, financial stress, job conflicts) must be understood through empathetic human dialogue.
3. **Self-Fulfilling Prophecies:** Early flags must never bias educator grading or student self-efficacy.
""")
