# Ethics Statement — Digital DNA Dropout Early-Warning System

## Purpose Limitation
This system is built solely to **support, not punish** students. Its outputs are shared only with teaching staff and coordinators. No automatic action is taken based on model predictions. The teacher is always in charge.

## Human-in-the-Loop
Every prediction is a recommendation. The dashboard prominently displays: "⚠️ Teacher decides. This tool supports — it does not replace — your professional judgement." No intervention is logged or applied without teacher input.

## Data Minimisation
Only data necessary for computing engagement signals is used: VLE interaction logs, assessment records, and registration data. No social media, biometrics, or facial recognition data is used. Protected attributes (gender, disability, age band, IMD band, region) are **excluded from model inputs** by default and used only for post-hoc fairness auditing.

## Consent & Transparency
In a real deployment:
- Students must be informed that their learning data is processed for early-warning purposes.
- An opt-out pathway should be available.
- Risk scores must not be shown directly to students.

## India's Digital Personal Data Protection Act, 2023 (DPDP Act)
Design considerations (not legal advice):
- **Lawful purpose & consent (§ 4–6):** Processing must be for a specific, lawful purpose communicated to the data principal. Explicit or deemed consent required.
- **Notice (§ 5):** Data principals must receive a clear notice about what data is processed and why.
- **Purpose limitation (§ 6):** Data collected for academic support must not be repurposed.
- **Data minimisation:** Only the minimum data necessary for the stated purpose should be used.
- **Retention limits:** Student data should be purged after the academic period or upon graduation/withdrawal, unless a legal basis for retention exists.
- **Grievance redressal (§ 13):** An institutional contact point must be designated for data-related complaints.
- **Children's data (§ 9):** Special safeguards apply for students under 18.

## Fairness Caveats
Fairness metrics are reported honestly. The model is not certified as fair. Known disparities (by demographic group) are listed in MODEL_CARD.md. Recommended future work: per-group threshold calibration.

## Risk of Stigmatisation / Self-Fulfilling Prophecy
Labelling a student as "high risk" may change how teachers interact with them in ways that reinforce rather than reduce risk. Mitigation: frame outputs as "needs additional support," not "will drop out."

## Teacher-Only Visibility
Risk scores are visible only to authenticated teaching staff. Students cannot see their own risk scores via this system.

## Audit Log
Every view of a student's profile is logged (`audit_log` table) with teacher handle, timestamp, and action. This supports accountability and data governance review.

## Data Deletion
Instructions for purging student records must be provided in the deployment documentation. The SQLite `app.db` and parquet files in `data/` must be securely deleted after the retention period.

## Limitations Acknowledgement
- Based on OULAD (UK distance-learning); may not generalise to Indian residential colleges.
- Click volume is a proxy for engagement; offline activity is not captured.
- Label is administrative withdrawal, not genuine disengagement.
- Model performance on real institutional data is unknown until retrained and re-evaluated.
