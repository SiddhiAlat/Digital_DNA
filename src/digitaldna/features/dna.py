"""DNA fusion features: drift index, block drifts, composite flags.

Note (BUG-03): The outer group loop is O(n_enrolments) Python iterations.
The inner per-week computation uses numpy, so it is fast per-step.
A fully vectorised (zero-Python-loop) version would require a custom
cumulative-sum prefix-window approach; the current implementation is
correct and acceptable for synthetic data (~3k enrolments) but will be
slow on real OULAD (~32k students). TODO: replace inner loop with
numpy searchsorted+cumsum window for production scale.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _z_score_block(vals: np.ndarray) -> np.ndarray:
    """Global z-score normalisation per column, ignore NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(vals, axis=0)
        std = np.nanstd(vals, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (vals - mean) / std


def _cosine_drift_vectorised(
    df: pd.DataFrame,
    vec_cols: list[str],
    enrol_keys: list[str],
    baseline_weeks: int,
) -> pd.Series:
    """Compute cosine drift for each (enrolment, week) in a fully vectorised way.

    For each enrolment:
      - baseline = row-mean of z-vectors for weeks < baseline_weeks
      - current  = row-mean of z-vectors for weeks [t-1, t]
      - drift    = 1 - cosine_sim(baseline, current)
    """
    if not vec_cols:
        return pd.Series(0.0, index=df.index)

    vals = df[vec_cols].values.astype(float)  # (N, D)
    weeks = df["week"].values                 # (N,)

    # Enrolment integer group ids for vectorised groupby
    group_keys = df[enrol_keys].astype(str).agg("_".join, axis=1)
    group_ids, _ = pd.factorize(group_keys, sort=False)

    n_rows, D = vals.shape
    n_groups = group_ids.max() + 1

    # --- Baseline: mean of rows where week < baseline_weeks, per enrolment ---
    baseline_sum = np.zeros((n_groups, D), dtype=float)
    # BUG-04 FIX: track per-feature NaN-aware counts instead of per-row count.
    # Using shape (n_groups, D) so each feature dimension is counted independently.
    baseline_cnt = np.zeros((n_groups, D), dtype=float)

    base_mask = weeks < baseline_weeks
    for i in np.where(base_mask)[0]:
        g = group_ids[i]
        row = vals[i]
        ok = ~np.isnan(row)
        baseline_sum[g, ok] += row[ok]
        baseline_cnt[g, ok] += 1  # per-feature count (not per-row)

    # Safe divide: where count == 0, denominator becomes 1 (result stays 0)
    baseline_cnt_safe = np.where(baseline_cnt < 1, 1.0, baseline_cnt)
    baseline_mean = baseline_sum / baseline_cnt_safe  # (n_groups, D)

    # --- Current: mean of rows at [week-1, week], per row ---
    # We need current_mean per row based on the group's data at t-1 and t.
    # Strategy: for each row i (week t), collect rows in same group with week in [t-1, t]
    # Vectorise: pre-build (group_id -> sorted_weeks -> cumulative_sum_array)
    # For each row, do a lookup.

    # Build per-group arrays sorted by week
    drift = np.zeros(n_rows, dtype=float)

    # Sort by group, then week
    sort_idx = np.lexsort((weeks, group_ids))
    sorted_groups = group_ids[sort_idx]
    sorted_weeks = weeks[sort_idx]
    sorted_vals = vals[sort_idx]

    # Cumulative sum within each group (prefix sum for sliding window)
    # We'll compute it group-by-group using np.split (vectorised per group)
    group_starts = np.searchsorted(sorted_groups, np.arange(n_groups), side="left")
    group_ends = np.searchsorted(sorted_groups, np.arange(n_groups), side="right")

    # Build lookup: sorted position -> original index
    orig_idx = sort_idx

    for g in range(n_groups):
        s, e = int(group_starts[g]), int(group_ends[g])
        if s == e:
            continue
        g_weeks = sorted_weeks[s:e]        # weeks for this group, sorted
        g_vals = sorted_vals[s:e]          # (T, D)
        g_orig = orig_idx[s:e]             # original row indices

        b_mean = baseline_mean[g]          # (D,)
        norm_b = np.linalg.norm(b_mean)

        for local_i in range(len(g_weeks)):
            t = g_weeks[local_i]
            if t < baseline_weeks:
                # drift = 0 during baseline period
                continue
            # Current window: weeks t-1 and t
            win_mask = (g_weeks >= t - 1) & (g_weeks <= t)
            win_vecs = g_vals[win_mask]
            if len(win_vecs) == 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                c_mean = np.nanmean(win_vecs, axis=0)
            c_mean = np.where(np.isnan(c_mean), 0.0, c_mean)
            norm_c = np.linalg.norm(c_mean)
            if norm_b < 1e-9 or norm_c < 1e-9:
                val = 0.0
            else:
                cos_sim = np.dot(b_mean, c_mean) / (norm_b * norm_c)
                val = float(1.0 - np.clip(cos_sim, -1.0, 1.0))
            drift[g_orig[local_i]] = val

    return pd.Series(drift, index=df.index)


def compute_dna_features(df: pd.DataFrame, cfg: Any) -> pd.DataFrame:
    """Add dna__ features to the student-week grid (vectorised)."""
    df = df.copy()
    baseline_weeks: int = cfg.features.baseline_weeks
    enrol_keys = ["code_module", "code_presentation", "id_student"]

    acad_cols = [c for c in df.columns if c.startswith("acad__")]
    beh_cols  = [c for c in df.columns if c.startswith("beh__")]
    eng_cols  = [c for c in df.columns if c.startswith("eng__")]

    # --- Z-score each block globally ---
    if acad_cols:
        z_acad = _z_score_block(df[acad_cols].values.astype(float))
        z_acad_cols = [f"_za_{c}" for c in acad_cols]
        for i, zc in enumerate(z_acad_cols):
            df[zc] = z_acad[:, i]
    else:
        z_acad_cols = []

    if beh_cols:
        z_beh = _z_score_block(df[beh_cols].values.astype(float))
        z_beh_cols = [f"_zb_{c}" for c in beh_cols]
        for i, zc in enumerate(z_beh_cols):
            df[zc] = z_beh[:, i]
    else:
        z_beh_cols = []

    if eng_cols:
        z_eng = _z_score_block(df[eng_cols].values.astype(float))
        z_eng_cols = [f"_ze_{c}" for c in eng_cols]
        for i, zc in enumerate(z_eng_cols):
            df[zc] = z_eng[:, i]
    else:
        z_eng_cols = []

    logger.info("Computing DNA drift features (vectorised) …")

    df["dna__drift_acad"] = _cosine_drift_vectorised(df, z_acad_cols, enrol_keys, baseline_weeks)
    df["dna__drift_beh"]  = _cosine_drift_vectorised(df, z_beh_cols,  enrol_keys, baseline_weeks)
    df["dna__drift_eng"]  = _cosine_drift_vectorised(df, z_eng_cols,  enrol_keys, baseline_weeks)
    df["dna__drift"]      = df[["dna__drift_acad", "dna__drift_beh", "dna__drift_eng"]].mean(axis=1)

    # --- Composite flags ---
    if "beh__clicks_w" in df.columns and "acad__avg_score" in df.columns:
        clicks_25pct = df.groupby(["code_module", "code_presentation", "week"])["beh__clicks_w"].transform(
            lambda x: x.quantile(0.25)
        )
        df["dna__low_activity_low_scores"] = (
            (df["beh__clicks_w"] < clicks_25pct) & (df["acad__avg_score"] < 40)
        ).astype(float)
    else:
        df["dna__low_activity_low_scores"] = 0.0

    if "beh__zero_week_streak" in df.columns and "acad__pct_late" in df.columns:
        df["dna__silent_and_late"] = (
            (df["beh__zero_week_streak"] >= 2) & (df["acad__pct_late"] >= 0.5)
        ).astype(float)
    else:
        df["dna__silent_and_late"] = 0.0

    # Drop internal z-score columns
    drop_cols = z_acad_cols + z_beh_cols + z_eng_cols
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    logger.info("✓ DNA features computed")
    return df
