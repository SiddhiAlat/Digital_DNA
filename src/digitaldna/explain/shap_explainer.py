"""SHAP Pipeline: TreeExplainer, feature-group importance, and explanation generation (Section 11.1)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from digitaldna.explain.reasons import generate_student_explanation
from digitaldna.features.registry import FEATURE_GROUPS

logger = logging.getLogger(__name__)


def run_shap_pipeline(
    df: pd.DataFrame,
    splits: dict[str, list[str]],
    cfg: Any,
    root: Path,
    debug: bool = False,
) -> None:
    """Run full SHAP explanation pipeline on test split."""
    logger.info("Starting SHAP explanation pipeline …")

    models_dir = root / cfg.paths.artifacts / "models"
    exp_dir = root / cfg.paths.artifacts / "explanations"
    tables_dir = root / cfg.paths.artifacts / "tables"
    figs_dir = root / cfg.paths.artifacts / "figures"

    exp_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Find the primary explainable model artifact
    candidate_paths = [
        models_dir / "E7.joblib",
        models_dir / "xgb_all.joblib",
        models_dir / "B3.joblib",
    ]
    model_path = next((p for p in candidate_paths if p.exists()), None)
    if model_path is None:
        logger.warning("No trained XGBoost model found in %s — train one first", models_dir)
        return

    saved = joblib.load(model_path)
    model = saved["model"]
    feature_cols = saved["feature_cols"]
    tau = saved.get("threshold", 0.5)

    if "enrol_key" not in df.columns:
        df["enrol_key"] = df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)

    # Test split observations
    test_df = df[df["enrol_key"].isin(splits["test"])].copy()
    if debug and len(test_df) > 500:
        test_df = test_df.sample(500, random_state=cfg.seed)

    X_test = test_df[feature_cols].copy()
    probs = model.predict_proba(X_test)[:, 1]
    test_df["risk_raw"] = probs

    logger.info("Computing TreeSHAP values for %d student-week rows …", len(X_test))
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_test)
    base_val = float(explainer.expected_value) if np.isscalar(explainer.expected_value) else float(explainer.expected_value[1])

    # 1. Save SHAP Parquet
    shap_df = test_df[["code_module", "code_presentation", "id_student", "week", "enrol_key", "risk_raw"]].copy()
    shap_df["base_value"] = base_val
    for i, col in enumerate(feature_cols):
        shap_df[f"shap__{col}"] = shap_vals[:, i]

    out_parquet = exp_dir / "shap_test.parquet"
    shap_df.to_parquet(out_parquet, index=False)
    logger.info("✓ Saved SHAP values to %s", out_parquet.name)

    # 2. Feature-group importance: sum |SHAP| by group (acad, beh, eng, dna, ctx)
    group_sums = {"acad": 0.0, "beh": 0.0, "eng": 0.0, "dna": 0.0, "ctx": 0.0}
    feat_importance_list = []

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    for i, col in enumerate(feature_cols):
        val = float(mean_abs_shap[i])
        grp = FEATURE_GROUPS.get(col, "ctx")
        if grp in group_sums:
            group_sums[grp] += val
        feat_importance_list.append({"feature": col, "group": grp, "mean_abs_shap": val})

    total_importance = sum(group_sums.values()) or 1.0
    t6_rows = []
    for grp, val in group_sums.items():
        t6_rows.append({
            "Signal_Group": grp.upper(),
            "Total_Abs_SHAP": round(val, 4),
            "Share_Pct": round(val / total_importance * 100, 2),
        })

    t6_df = pd.DataFrame(t6_rows).sort_values("Share_Pct", ascending=False)
    t6_df.to_csv(tables_dir / "T6_feature_group_importance.csv", index=False)
    t6_df.to_latex(tables_dir / "T6_feature_group_importance.tex", index=False)
    logger.info("✓ Saved Table T6 (Feature Group Importance)")

    # 3. Figure F9: Grouped Bar Chart of Signal Group Drivers
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#008080", "#2E8B57", "#FFA500", "#FF6B6B", "#4682B4"]
    ax.bar(t6_df["Signal_Group"], t6_df["Share_Pct"], color=colors[:len(t6_df)], edgecolor="black", alpha=0.85)
    ax.set_ylabel("Share of Global Risk Importance (%)")
    ax.set_title("Signal Group Contributions to Student Dropout Risk (SHAP)")
    for bar in ax.patches:
        ax.annotate(f"{bar.get_height():.1f}%",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=10, xytext=(0, 3), textcoords="offset points")
    fig.savefig(figs_dir / "F9_shap_group_importance.png", dpi=300, bbox_inches="tight")
    fig.savefig(figs_dir / "F9_shap_group_importance.svg", bbox_inches="tight")
    plt.close(fig)

    # 4. Generate structured reason explanations for sample / test students
    sample_explanations = {}
    for idx in range(min(50, len(test_df))):
        row = test_df.iloc[idx]
        key = f"{row['enrol_key']}_w{row['week']}"
        band = "High" if row["risk_raw"] >= tau else ("Medium" if row["risk_raw"] >= 0.30 else "Low")
        f_vals = X_test.iloc[idx].values
        s_vals = shap_vals[idx]

        expl = generate_student_explanation(
            feature_names=feature_cols,
            feature_values=f_vals,
            shap_values=s_vals,
            risk=float(row["risk_raw"]),
            band=band,
        )
        sample_explanations[key] = expl

    with open(exp_dir / "sample_reasons.json", "w") as f:
        json.dump(sample_explanations, f, indent=2)
    logger.info("✓ Saved sample reason outputs to sample_reasons.json")
