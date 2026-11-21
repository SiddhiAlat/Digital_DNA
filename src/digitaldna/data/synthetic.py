"""Synthetic OULAD-schema CSV generator for offline development and testing."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODULES = ["AAA", "BBB"]
PRESENTATIONS = ["2013B", "2013J"]
MODULE_LENGTH = 240  # days
N_STUDENTS_PER_CELL = 375  # 375 × 2 × 2 ≈ 3000 enrolments (debug: 50)

ACTIVITY_TYPES = [
    "oucontent", "resource", "page", "subpage", "htmlactivity",
    "forumng", "oucollaborate",
    "quiz", "questionnaire",
    "homepage",
    "url", "glossary",
]

IMD_BANDS = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
AGE_BANDS = ["0-35", "35-55", "55<="]
GENDERS = ["M", "F"]
REGIONS = ["East Anglian Region", "London Region", "Midland Region", "North Region", "South Region", "Wales Region"]
HIGHEST_ED = ["No Formal quals", "Lower Than A Level", "A Level or Equivalent", "HE Qualification", "Post Graduate Qualification"]
DISABILITIES = ["Y", "N"]
FINAL_RESULTS = ["Pass", "Fail", "Distinction", "Withdrawn"]


def generate_synthetic_oulad(
    output_dir: Path | str,
    seed: int = 42,
    debug: bool = False,
) -> dict[str, pd.DataFrame]:
    """Generate synthetic OULAD-schema CSVs and write them to output_dir.

    Returns the dict of DataFrames for immediate use.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    n_per_cell = 50 if debug else N_STUDENTS_PER_CELL
    logger.info("Generating synthetic OULAD data (n_per_cell=%d, debug=%s)", n_per_cell, debug)

    tables = _generate_all_tables(rng, n_per_cell)

    # Write to disk with _synthetic suffix
    for name, df in tables.items():
        path = output_dir / f"{name}_synthetic.csv"
        df.to_csv(path, index=False)
        logger.info("  wrote %s (%d rows)", path.name, len(df))

    return tables


def _generate_all_tables(rng: np.random.Generator, n_per_cell: int) -> dict[str, pd.DataFrame]:
    """Generate all OULAD tables as DataFrames."""
    # --- courses ---
    courses_rows = []
    for m in MODULES:
        for p in PRESENTATIONS:
            courses_rows.append({"code_module": m, "code_presentation": p, "module_presentation_length": MODULE_LENGTH})
    courses = pd.DataFrame(courses_rows)

    # --- assessments ---
    assessments, ass_map = _make_assessments(courses, rng)

    # --- studentInfo + studentRegistration ---
    student_info_rows = []
    student_reg_rows = []
    all_enrolments = []  # (module, presentation, id_student, withdrawal_day, is_withdrawn, engagement)

    student_id_counter = 1000
    for m in MODULES:
        for p in PRESENTATIONS:
            for _ in range(n_per_cell):
                sid = student_id_counter
                student_id_counter += 1

                engagement = float(rng.beta(2, 2))
                is_withdrawn = rng.random() < max(0.1, 0.5 - 0.4 * engagement)

                date_reg = int(rng.integers(-30, 0))

                if is_withdrawn:
                    withdrawal_day = int(rng.integers(40, MODULE_LENGTH - 10))
                    final_result = "Withdrawn"
                    # Edge case: a few Withdrawn with NaN date_unregistration
                    if rng.random() < 0.05:
                        date_unreg = np.nan
                    else:
                        date_unreg = withdrawal_day
                else:
                    withdrawal_day = None
                    final_result = rng.choice(["Pass", "Fail", "Distinction"], p=[0.5, 0.3, 0.2])
                    date_unreg = np.nan

                # Student info
                imd_band = rng.choice(IMD_BANDS) if rng.random() > 0.05 else np.nan  # 5% NaN
                student_info_rows.append({
                    "code_module": m,
                    "code_presentation": p,
                    "id_student": sid,
                    "gender": rng.choice(GENDERS),
                    "region": rng.choice(REGIONS),
                    "highest_education": rng.choice(HIGHEST_ED),
                    "imd_band": imd_band,
                    "age_band": rng.choice(AGE_BANDS),
                    "num_of_prev_attempts": int(rng.integers(0, 3)),
                    "studied_credits": int(rng.choice([60, 120, 180])),
                    "disability": rng.choice(DISABILITIES),
                    "final_result": final_result,
                })
                student_reg_rows.append({
                    "code_module": m,
                    "code_presentation": p,
                    "id_student": sid,
                    "date_registration": date_reg,
                    "date_unregistration": date_unreg,
                })

                all_enrolments.append({
                    "code_module": m,
                    "code_presentation": p,
                    "id_student": sid,
                    "withdrawal_day": withdrawal_day,
                    "is_withdrawn": is_withdrawn,
                    "engagement": engagement,
                    "final_result": final_result,
                })

    student_info = pd.DataFrame(student_info_rows)
    student_reg = pd.DataFrame(student_reg_rows)

    # --- vle (site catalogue) ---
    vle = _make_vle(courses, rng)

    # --- studentVle (click log) ---
    student_vle = _make_student_vle(all_enrolments, vle, rng)

    # --- studentAssessment ---
    student_assessment = _make_student_assessments(all_enrolments, assessments, rng)

    return {
        "courses": courses,
        "assessments": assessments,
        "studentInfo": student_info,
        "studentRegistration": student_reg,
        "vle": vle,
        "studentVle": student_vle,
        "studentAssessment": student_assessment,
    }


def _make_assessments(courses: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Generate assessment schedule for each module-presentation."""
    rows = []
    ass_map: dict[tuple[str, str], list[dict]] = {}
    ass_id = 1

    for _, row in courses.iterrows():
        m, p, _length = row["code_module"], row["code_presentation"], row["module_presentation_length"]
        key = (m, p)
        ass_map[key] = []

        # 3 TMAs at weeks 4, 8, 12
        for week in [4, 8, 12]:
            due_date = week * 7
            rec = {"id_assessment": ass_id, "code_module": m, "code_presentation": p,
                   "assessment_type": "TMA", "date": due_date, "weight": 20.0}
            rows.append(rec)
            ass_map[key].append(rec)
            ass_id += 1

        # 2 CMAs at weeks 6, 10
        for week in [6, 10]:
            due_date = week * 7
            rec = {"id_assessment": ass_id, "code_module": m, "code_presentation": p,
                   "assessment_type": "CMA", "date": due_date, "weight": 15.0}
            rows.append(rec)
            ass_map[key].append(rec)
            ass_id += 1

        # 1 Exam with NaN date (edge case)
        rec = {"id_assessment": ass_id, "code_module": m, "code_presentation": p,
               "assessment_type": "Exam", "date": np.nan, "weight": 30.0}
        rows.append(rec)
        ass_map[key].append(rec)
        ass_id += 1

    return pd.DataFrame(rows), ass_map


def _make_vle(courses: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Generate VLE site catalogue."""
    rows = []
    site_id = 1
    for _, row in courses.iterrows():
        m, p = row["code_module"], row["code_presentation"]
        for atype in ACTIVITY_TYPES:
            n_sites = int(rng.integers(2, 8))
            for _ in range(n_sites):
                rows.append({
                    "id_site": site_id,
                    "code_module": m,
                    "code_presentation": p,
                    "activity_type": atype,
                    "week_from": int(rng.integers(0, 5)),
                    "week_to": int(rng.integers(10, 34)),
                })
                site_id += 1
    return pd.DataFrame(rows)


def _make_student_vle(enrolments: list[dict], vle: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Generate student VLE click log."""
    rows = []
    vle_by_module: dict[tuple[str, str], np.ndarray] = {}
    for key, group in vle.groupby(["code_module", "code_presentation"]):
        vle_by_module[key] = group["id_site"].to_numpy()  # type: ignore[index]

    for enr in enrolments:
        m, p, sid = enr["code_module"], enr["code_presentation"], enr["id_student"]
        is_withdrawn = enr["is_withdrawn"]
        withdrawal_day = enr["withdrawal_day"]
        engagement = enr["engagement"]

        site_ids = vle_by_module.get((m, p))
        if site_ids is None or len(site_ids) == 0:
            continue

        # Zero-click edge case: 3% of students never click
        if rng.random() < 0.03:
            continue

        last_active_day = MODULE_LENGTH if not is_withdrawn else withdrawal_day

        # Generate weekly clicks for each day
        n_sites = len(site_ids)
        for day in range(0, int(last_active_day)):
            if is_withdrawn:
                # Decay clicks in final 4-6 weeks before withdrawal
                weeks_to_withdrawal = (withdrawal_day - day) / 7
                if weeks_to_withdrawal < 0:
                    break
                decay = 1.0 if weeks_to_withdrawal > 6 else max(0, weeks_to_withdrawal / 6) ** 2
                click_prob = engagement * decay
            else:
                click_prob = engagement

            if rng.random() > click_prob * 0.7:
                continue  # no click this day

            n_interactions = int(rng.poisson(engagement * 5 + 1))
            for _ in range(n_interactions):
                site_id = int(site_ids[rng.integers(0, n_sites)])
                clicks = int(rng.integers(1, 10))
                rows.append({
                    "code_module": m,
                    "code_presentation": p,
                    "id_student": sid,
                    "id_site": site_id,
                    "date": day,
                    "sum_click": clicks,
                })

    return pd.DataFrame(rows)


def _make_student_assessments(
    enrolments: list[dict],
    assessments: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate student assessment submissions."""
    rows = []
    ass_by_module: dict[tuple[str, str], pd.DataFrame] = {}
    for key, group in assessments.groupby(["code_module", "code_presentation"]):
        ass_by_module[key] = group  # type: ignore[index]

    for enr in enrolments:
        m, p, sid = enr["code_module"], enr["code_presentation"], enr["id_student"]
        is_withdrawn = enr["is_withdrawn"]
        withdrawal_day = enr["withdrawal_day"] or MODULE_LENGTH
        engagement = enr["engagement"]

        module_assessments = ass_by_module.get((m, p), pd.DataFrame())
        for _, ass in module_assessments.iterrows():
            # Skip exam or assessments past withdrawal
            due_date = ass["date"]
            if pd.isna(due_date):
                continue
            if is_withdrawn and due_date >= withdrawal_day:
                continue

            # Submission probability decays near withdrawal
            if is_withdrawn:
                weeks_to_withdrawal = (withdrawal_day - due_date) / 7
                sub_prob = engagement * min(1.0, weeks_to_withdrawal / 4)
            else:
                sub_prob = engagement * 0.9 + 0.1

            if rng.random() > sub_prob:
                continue  # missed this assessment

            # Submit on or slightly after due date
            lateness = int(rng.exponential(1.0) * (1 - engagement) * 3)
            date_submitted = int(due_date + lateness)
            score = max(0.0, min(100.0, rng.normal(60 + 30 * engagement, 15)))

            rows.append({
                "id_assessment": int(ass["id_assessment"]),
                "id_student": sid,
                "date_submitted": date_submitted,
                "is_banked": int(rng.random() < 0.05),
                "score": round(float(score), 1),
            })

    return pd.DataFrame(rows)
