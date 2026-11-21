"""Feature registry: maps feature names to their group."""

from __future__ import annotations

# FEATURE_GROUPS: maps feature_name → group string
# Groups: acad, beh, eng, dna, ctx
FEATURE_GROUPS: dict[str, str] = {
    # --- Behavioural ---
    "beh__clicks_w": "beh",
    "beh__active_days_w": "beh",
    "beh__sessions_proxy_w": "beh",
    "beh__days_since_last_activity": "beh",
    "beh__zero_week_streak": "beh",
    "beh__clicks_cum": "beh",
    "beh__clicks_roll2_mean": "beh",
    "beh__clicks_roll2_std": "beh",
    "beh__clicks_roll4_mean": "beh",
    "beh__clicks_roll4_std": "beh",
    "beh__clicks_change_prev2": "beh",
    "beh__active_days_change_prev2": "beh",
    "beh__clicks_trend4": "beh",
    "beh__prestart_clicks": "beh",
    "beh__first_activity_day": "beh",
    "beh__never_active": "beh",
    # --- Academic ---
    "acad__n_due": "acad",
    "acad__n_submitted": "acad",
    "acad__submission_rate": "acad",
    "acad__n_missed": "acad",
    "acad__avg_score": "acad",
    "acad__weighted_avg_score": "acad",
    "acad__last_score": "acad",
    "acad__score_trend": "acad",
    "acad__avg_lateness_days": "acad",
    "acad__pct_late": "acad",
    "acad__min_score": "acad",
    "acad__score_drop_last": "acad",
    "acad__is_banked_share": "acad",
    "acad__no_assessment_yet": "acad",
    "acad__score_missing": "acad",
    # --- Engagement ---
    "eng__distinct_sites_w": "eng",
    "eng__distinct_types_w": "eng",
    "eng__share_content_w": "eng",
    "eng__share_forum_w": "eng",
    "eng__share_quiz_w": "eng",
    "eng__share_live_w": "eng",
    "eng__share_nav_w": "eng",
    "eng__share_other_w": "eng",
    "eng__forum_clicks_cum": "eng",
    "eng__forum_active": "eng",
    "eng__quiz_clicks_cum": "eng",
    "eng__content_coverage": "eng",
    "eng__peer_z_clicks": "eng",
    "eng__peer_pct_clicks": "eng",
    "eng__peer_z_submission_rate": "eng",
    # --- DNA fusion ---
    "dna__drift": "dna",
    "dna__drift_acad": "dna",
    "dna__drift_beh": "dna",
    "dna__drift_eng": "dna",
    "dna__low_activity_low_scores": "dna",
    "dna__silent_and_late": "dna",
    # --- Context / Static ---
    "ctx__num_prev_attempts": "ctx",
    "ctx__studied_credits": "ctx",
    "ctx__registered_days_before_start": "ctx",
    "ctx__week": "ctx",
    "ctx__module_len": "ctx",
}


def get_feature_cols(group: str | None = None) -> list[str]:
    """Return feature column names, optionally filtered by group."""
    if group is None:
        return list(FEATURE_GROUPS.keys())
    return [k for k, v in FEATURE_GROUPS.items() if v == group]


def get_feature_set(feature_set: str, available_cols: list[str]) -> list[str]:
    """Return feature columns for a named feature set.

    feature_set: "acad" | "beh" | "eng" | "acad_beh" | "beh_eng" | "acad_beh_eng" | "all"
    """
    group_map: dict[str, list[str]] = {
        "acad": ["acad", "ctx"],
        "beh": ["beh", "ctx"],
        "eng": ["eng", "ctx"],
        "acad_beh": ["acad", "beh", "ctx"],
        "beh_eng": ["beh", "eng", "ctx"],
        "acad_beh_eng": ["acad", "beh", "eng", "ctx"],
        "all": ["acad", "beh", "eng", "dna", "ctx"],
        "acad_only_b4": ["acad", "ctx"],  # B4 baseline
    }
    groups = group_map.get(feature_set, ["acad", "beh", "eng", "dna", "ctx"])
    wanted = {k for k, v in FEATURE_GROUPS.items() if v in groups}
    # Also include ctx__module_* one-hot cols from available cols
    extra_ctx = [c for c in available_cols if c.startswith("ctx__module_")]
    return [c for c in available_cols if c in wanted or c in extra_ctx]
