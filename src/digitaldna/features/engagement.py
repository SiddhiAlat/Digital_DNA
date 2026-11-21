"""Engagement features (eng__) from studentVle ⨝ vle."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CONTENT_TYPES = {"oucontent", "resource", "page", "subpage", "htmlactivity", "dualpane", "folder", "sharedsubpage", "repeatactivity"}
FORUM_TYPES = {"forumng", "oucollaborate", "ouwiki"}
QUIZ_TYPES = {"quiz", "externalquiz", "questionnaire"}
LIVE_TYPES = {"ouelluminate"}
NAV_TYPES = {"homepage"}
GROUPS = ["content", "forum", "quiz", "live", "nav", "other"]


def _get_group(activity_type: str) -> str:
    t = str(activity_type).lower()
    if t in CONTENT_TYPES:
        return "content"
    if t in FORUM_TYPES:
        return "forum"
    if t in QUIZ_TYPES:
        return "quiz"
    if t in LIVE_TYPES:
        return "live"
    if t in NAV_TYPES:
        return "nav"
    return "other"


def compute_engagement_features(
    df: pd.DataFrame,
    student_vle: pd.DataFrame,
    vle: pd.DataFrame,
    cfg: Any,
) -> pd.DataFrame:
    """Add eng__ features to the student-week grid using vectorized operations."""
    df = df.copy()
    enrol_keys = ["code_module", "code_presentation", "id_student"]

    # Add activity group to vle catalogue
    vle = vle.copy()
    vle["act_group"] = vle["activity_type"].apply(_get_group)

    # Merge group onto student_vle
    svle = student_vle.merge(
        vle[["id_site", "code_module", "code_presentation", "act_group"]],
        on=["id_site", "code_module", "code_presentation"],
        how="left",
    )
    svle["act_group"] = svle["act_group"].fillna("other")
    svle = svle[svle["date"] >= 0].copy()  # exclude pre-start
    svle["week"] = (svle["date"] // 7).astype(int)

    logger.debug("Aggregating weekly engagement metrics …")

    # Weekly distinct sites and distinct activity types
    weekly_agg = svle.groupby(enrol_keys + ["week"]).agg(
        eng__distinct_sites_w=("id_site", "nunique"),
        eng__distinct_types_w=("act_group", "nunique"),
    ).reset_index()

    # Clicks per activity group per week
    group_piv = svle.pivot_table(
        index=enrol_keys + ["week"],
        columns="act_group",
        values="sum_click",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()

    for grp in GROUPS:
        if grp not in group_piv.columns:
            group_piv[grp] = 0

    weekly_agg = weekly_agg.merge(group_piv, on=enrol_keys + ["week"], how="left")

    # Merge weekly aggregates into main grid
    df = df.merge(weekly_agg, on=enrol_keys + ["week"], how="left")

    df["eng__distinct_sites_w"] = df["eng__distinct_sites_w"].fillna(0).astype(float)
    df["eng__distinct_types_w"] = df["eng__distinct_types_w"].fillna(0).astype(float)

    # Group shares
    total_w = df["clicks_w"] if "clicks_w" in df.columns else df[GROUPS].sum(axis=1)
    for grp in GROUPS:
        grp_col = grp
        df[f"eng__share_{grp}_w"] = np.where(total_w > 0, df[grp_col].fillna(0) / total_w, 0.0)

    # Cumulative forum and quiz clicks
    df = df.sort_values(enrol_keys + ["week"]).reset_index(drop=True)
    df["forum"] = df["forum"].fillna(0)
    df["quiz"] = df["quiz"].fillna(0)
    df["eng__forum_clicks_cum"] = df.groupby(enrol_keys)["forum"].cumsum().astype(float)
    df["eng__forum_active"] = (df["eng__forum_clicks_cum"] > 0).astype(float)
    df["eng__quiz_clicks_cum"] = df.groupby(enrol_keys)["quiz"].cumsum().astype(float)

    # Clean up temporary group columns
    df.drop(columns=[g for g in GROUPS if g in df.columns], inplace=True)

    # Cumulative content coverage: distinct sites visited up to week t / total available
    logger.debug("Computing content coverage …")
    total_sites_by_mp = vle.groupby(["code_module", "code_presentation"])["id_site"].nunique().to_dict()

    # Find earliest week each (enrolment, site) was visited
    first_site_visit = svle.groupby(enrol_keys + ["id_site"])["week"].min().reset_index()
    # Count how many new sites visited each week per enrolment
    new_sites_per_week = first_site_visit.groupby(enrol_keys + ["week"])["id_site"].count().reset_index()
    new_sites_per_week.rename(columns={"id_site": "new_sites_w"}, inplace=True)

    df = df.merge(new_sites_per_week, on=enrol_keys + ["week"], how="left")
    df["new_sites_w"] = df["new_sites_w"].fillna(0)
    df["cum_sites"] = df.groupby(enrol_keys)["new_sites_w"].cumsum()

    # Normalize by total sites
    df["_total_sites"] = df.apply(lambda r: total_sites_by_mp.get((r["code_module"], r["code_presentation"]), 1), axis=1)
    df["eng__content_coverage"] = (df["cum_sites"] / df["_total_sites"].clip(lower=1)).astype(float)
    df.drop(columns=["new_sites_w", "cum_sites", "_total_sites"], inplace=True)

    # Peer features
    df = _add_peer_features(df)

    return df


def _add_peer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add peer z-score and percentile features."""
    # eng__peer_z_clicks: z-score of beh__clicks_w vs same (presentation, week) peers
    peer_stats = df.groupby(["code_module", "code_presentation", "week"])["beh__clicks_w"].agg(["mean", "std"])
    # BUG-12 FIX: Use consistent std floor of 1.0 for clicks z-score (same as submission rate
    # peer z-score below uses 0.01). Using 1.0 here keeps click z-scores on a comparable scale.
    peer_stats["std"] = peer_stats["std"].fillna(0).clip(lower=1.0)
    peer_stats = peer_stats.reset_index()

    df = df.merge(peer_stats.rename(columns={"mean": "_peer_clicks_mean", "std": "_peer_clicks_std"}),
                  on=["code_module", "code_presentation", "week"], how="left")
    df["eng__peer_z_clicks"] = (df["beh__clicks_w"] - df["_peer_clicks_mean"]) / df["_peer_clicks_std"]
    df.drop(columns=["_peer_clicks_mean", "_peer_clicks_std"], inplace=True)

    # eng__peer_pct_clicks: percentile rank of cumulative clicks
    def pct_rank(x: pd.Series) -> pd.Series:
        return x.rank(pct=True, method="average")

    df["eng__peer_pct_clicks"] = df.groupby(["code_module", "code_presentation", "week"])["beh__clicks_cum"].transform(pct_rank)

    # eng__peer_z_submission_rate: z-score of acad__submission_rate
    if "acad__submission_rate" in df.columns:
        sub_stats = df.groupby(["code_module", "code_presentation", "week"])["acad__submission_rate"].agg(["mean", "std"])
        # BUG-12 FIX: Align std floor to 1.0 (same as clicks) for consistent z-score scale.
        # Previous value of 0.01 produced submission-rate z-scores on a much larger scale than click z-scores.
        sub_stats["std"] = sub_stats["std"].fillna(0).clip(lower=1.0)
        sub_stats = sub_stats.reset_index()
        df = df.merge(sub_stats.rename(columns={"mean": "_peer_sub_mean", "std": "_peer_sub_std"}),
                      on=["code_module", "code_presentation", "week"], how="left")
        df["eng__peer_z_submission_rate"] = (df["acad__submission_rate"] - df["_peer_sub_mean"]) / df["_peer_sub_std"]
        df.drop(columns=["_peer_sub_mean", "_peer_sub_std"], inplace=True)
    else:
        df["eng__peer_z_submission_rate"] = 0.0

    return df
