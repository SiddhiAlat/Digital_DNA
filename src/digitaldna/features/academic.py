"""Academic features (acad__) from assessments + studentAssessment."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_ACAD_COLS = [
    "acad__n_due", "acad__n_submitted", "acad__submission_rate", "acad__n_missed",
    "acad__avg_score", "acad__weighted_avg_score", "acad__last_score", "acad__score_trend",
    "acad__avg_lateness_days", "acad__pct_late", "acad__min_score", "acad__score_drop_last",
    "acad__is_banked_share", "acad__no_assessment_yet", "acad__score_missing",
]


def compute_academic_features(
    df: pd.DataFrame,
    assessments: pd.DataFrame,
    student_assessment: pd.DataFrame,
    cfg: Any,
) -> pd.DataFrame:
    """Add acad__ features to the student-week grid efficiently."""
    df = df.copy()
    enrol_keys = ["code_module", "code_presentation", "id_student"]

    # Fix exam NaN dates: treat as module_presentation_length
    ass = assessments.copy()
    module_lengths = df[["code_module", "code_presentation", "module_presentation_length"]].drop_duplicates()
    ass = ass.merge(module_lengths, on=["code_module", "code_presentation"], how="left")
    ass["date"] = ass["date"].fillna(ass["module_presentation_length"])

    # Pre-merge student assessments with assessment info
    sa_merged = student_assessment.merge(
        ass[["id_assessment", "code_module", "code_presentation", "date", "weight"]],
        on="id_assessment",
        how="inner",
    )

    # Group assessments by (module, presentation) as list of dicts sorted by date
    ass_by_mp: dict[tuple[str, str], list[dict]] = {}
    for (m, p), grp in ass.groupby(["code_module", "code_presentation"]):
        ass_by_mp[(m, p)] = grp.sort_values("date").to_dict("records")

    # Group student submissions by (module, presentation, student)
    subs_by_enrol: dict[tuple, list[dict]] = {}
    for (m, p, sid), grp in sa_merged.groupby(["code_module", "code_presentation", "id_student"]):
        subs_by_enrol[(m, p, int(sid))] = grp.to_dict("records")

    # Fast row-by-row computation
    logger.debug("Computing academic features per enrolment …")
    feature_records = []

    # Sort grid by enrolment and week
    df = df.sort_values(enrol_keys + ["week"]).reset_index(drop=True)

    # Group by enrolment
    for (m, p, sid), enrol_group in df.groupby(enrol_keys, sort=False):
        mp_ass = ass_by_mp.get((m, p), [])
        st_subs = subs_by_enrol.get((m, p, int(sid)), [])
        
        # Submissions map by id_assessment for fast lookup
        subs_map = {s["id_assessment"]: s for s in st_subs}

        for week, idx in zip(enrol_group["week"], enrol_group.index):
            as_of_day = 7 * (int(week) + 1)
            
            # Assessments due so far
            due = [a for a in mp_ass if a["date"] < as_of_day]
            n_due = len(due)
            
            feats = {"_idx": idx, "acad__n_due": float(n_due)}
            
            if n_due == 0:
                feats["acad__no_assessment_yet"] = 1.0
                feats["acad__n_submitted"] = 0.0
                feats["acad__submission_rate"] = 1.0
                feats["acad__n_missed"] = 0.0
                feats["acad__avg_score"] = np.nan
                feats["acad__weighted_avg_score"] = np.nan
                feats["acad__last_score"] = np.nan
                feats["acad__score_trend"] = 0.0
                feats["acad__avg_lateness_days"] = 0.0
                feats["acad__pct_late"] = 0.0
                feats["acad__min_score"] = np.nan
                feats["acad__score_drop_last"] = 0.0
                feats["acad__is_banked_share"] = 0.0
                feats["acad__score_missing"] = 0.0
                feature_records.append(feats)
                continue

            feats["acad__no_assessment_yet"] = 0.0
            
            # Submissions submitted before as_of_day for due assessments
            submitted_ass = []
            for a in due:
                sub = subs_map.get(a["id_assessment"])
                if sub and sub["date_submitted"] < as_of_day:
                    submitted_ass.append((a, sub))

            n_sub = len(submitted_ass)
            feats["acad__n_submitted"] = float(n_sub)
            feats["acad__submission_rate"] = float(n_sub / n_due)
            feats["acad__n_missed"] = float(n_due - n_sub)

            if n_sub == 0:
                feats["acad__avg_score"] = np.nan
                feats["acad__weighted_avg_score"] = np.nan
                feats["acad__last_score"] = np.nan
                feats["acad__score_trend"] = 0.0
                feats["acad__avg_lateness_days"] = 0.0
                feats["acad__pct_late"] = 0.0
                feats["acad__min_score"] = np.nan
                feats["acad__score_drop_last"] = 0.0
                feats["acad__is_banked_share"] = 0.0
                feats["acad__score_missing"] = 1.0
                feature_records.append(feats)
                continue

            scores = [sub["score"] for _, sub in submitted_ass if not np.isnan(sub["score"])]
            feats["acad__avg_score"] = float(np.mean(scores)) if scores else np.nan
            feats["acad__score_missing"] = 1.0 if not scores or np.isnan(feats["acad__avg_score"]) else 0.0
            feats["acad__min_score"] = float(min(scores)) if scores else np.nan

            # Weighted average
            weights = [a["weight"] for a, sub in submitted_ass if not np.isnan(sub["score"])]
            total_weight = sum(weights)
            if total_weight > 0 and scores:
                feats["acad__weighted_avg_score"] = float(sum(s * w for s, w in zip(scores, weights)) / total_weight)
            else:
                feats["acad__weighted_avg_score"] = feats["acad__avg_score"]

            # Sort submitted by due date
            submitted_ass.sort(key=lambda item: item[0]["date"])
            ordered_scores = [sub["score"] for _, sub in submitted_ass if not np.isnan(sub["score"])]
            feats["acad__last_score"] = float(ordered_scores[-1]) if ordered_scores else np.nan
            feats["acad__score_drop_last"] = float(ordered_scores[-1] - ordered_scores[-2]) if len(ordered_scores) >= 2 else 0.0

            # Score trend
            if len(ordered_scores) >= 2:
                last3 = ordered_scores[-3:]
                t = np.arange(len(last3), dtype=float)
                feats["acad__score_trend"] = float(np.polyfit(t, last3, 1)[0])
            else:
                feats["acad__score_trend"] = 0.0

            # Lateness
            latenesses = [max(0.0, sub["date_submitted"] - a["date"]) for a, sub in submitted_ass]
            feats["acad__avg_lateness_days"] = float(np.mean(latenesses)) if latenesses else 0.0
            feats["acad__pct_late"] = float(sum(l > 0 for l in latenesses) / len(latenesses)) if latenesses else 0.0

            # Banked share
            banked = [sub.get("is_banked", 0) for _, sub in submitted_ass]
            feats["acad__is_banked_share"] = float(sum(banked) / len(banked)) if banked else 0.0

            feature_records.append(feats)

    acad_df = pd.DataFrame(feature_records).set_index("_idx")
    for col in acad_df.columns:
        df[col] = acad_df[col]

    # Impute missing average score with cohort/global median
    med = df["acad__avg_score"].median()
    df["acad__avg_score"] = df["acad__avg_score"].fillna(med if not np.isnan(med) else 70.0)
    df["acad__weighted_avg_score"] = df["acad__weighted_avg_score"].fillna(med if not np.isnan(med) else 70.0)

    return df
