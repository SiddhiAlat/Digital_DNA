"""Report generator: tables T1–T6 (CSV + LaTeX) and figures F1–F10 (PNG + SVG)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from digitaldna.evaluation.calibration import compute_calibration_curve_data
from digitaldna.evaluation.earliness import compute_earliness_metrics
from digitaldna.evaluation.fairness import run_fairness_audit
from digitaldna.evaluation.metrics import compute_per_week_metrics

logger = logging.getLogger(__name__)

# Style settings
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({"font.size": 11, "figure.autolayout": True})


def _save_table(df: pd.DataFrame, root: Path, name: str) -> None:
    """Save dataframe as CSV and LaTeX (.tex)."""
    tbl_dir = root / "artifacts" / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tbl_dir / f"{name}.csv"
    tex_path = tbl_dir / f"{name}.tex"
    df.to_csv(csv_path, index=False)
    try:
        tex_content = df.to_latex(index=False, escape=True)
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(tex_content)
    except Exception as e:
        logger.warning("LaTeX conversion failed for %s: %s", name, e)


def _save_figure(fig: plt.Figure, root: Path, name: str) -> None:
    """Save matplotlib figure as PNG (300 dpi) and SVG."""
    fig_dir = root / "artifacts" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / f"{name}.png"
    svg_path = fig_dir / f"{name}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved figure: %s", png_path.name)


def generate_ablation_report(
    exp_results: dict[str, dict[str, Any]],
    cfg: Any,
    root: Path,
) -> None:
    """Generate tables T2, T3 and figure F3 from experiment results."""
    logger.info("Generating ablation tables and figures …")

    # Table T2: Ablations E1–E7
    ablation_ids = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    t2_rows = []
    for eid in ablation_ids:
        if eid in exp_results:
            r = exp_results[eid]
            ci = r.get("bootstrap_ci", {}).get("pr_auc", {})
            ci_str = f"[{ci.get('low', float('nan')):.3f}, {ci.get('high', float('nan')):.3f}]" if "low" in ci else "—"
            t2_rows.append({
                "Exp": eid,
                "Description": r.get("description", eid),
                "Features": r.get("feature_set", ""),
                "N_Features": r.get("n_features", 0),
                "Val_PRAUC": round(r.get("val_prauc", float("nan")), 4),
                "Test_PRAUC": round(r.get("test_prauc", float("nan")), 4),
                "PRAUC_95CI": ci_str,
                "Test_ROCAUC": round(r.get("test_rocauc", float("nan")), 4),
                "Test_F1": round(r.get("test_f1", float("nan")), 4),
            })
    t2_df = pd.DataFrame(t2_rows)
    _save_table(t2_df, root, "T2_ablation_study")

    # Table T3: Model Comparison
    comp_ids = ["E0", "E8_logreg", "E8_rf", "E6", "E7", "E9_dna_net", "E10"]
    t3_rows = []
    for eid in comp_ids:
        if eid in exp_results:
            r = exp_results[eid]
            t3_rows.append({
                "Model_ID": eid,
                "Model": r.get("model", eid),
                "Description": r.get("description", eid),
                "Test_PRAUC": round(r.get("test_prauc", r.get("mean_prauc", float("nan"))), 4),
                "Test_ROCAUC": round(r.get("test_rocauc", float("nan")), 4),
                "Test_F1": round(r.get("test_f1", float("nan")), 4),
                "Training_Time_s": round(r.get("training_time_sec", 0.0), 1),
            })
    t3_df = pd.DataFrame(t3_rows)
    _save_table(t3_df, root, "T3_model_comparison")

    # Figure F3: Ablation Bar Chart
    if len(t2_df) > 0:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(t2_df["Exp"], t2_df["Test_PRAUC"], color="#008080", alpha=0.85, edgecolor="black")
        ax.set_ylabel("Test PR-AUC")
        ax.set_title("Ablation Study: Signal Contributions to Dropout Early Warning (PR-AUC)")
        ax.set_ylim(0, max(0.8, t2_df["Test_PRAUC"].max() + 0.1))
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.015, f"{yval:.3f}", ha="center", va="bottom", fontsize=9)
        _save_figure(fig, root, "F3_ablation_bar_chart")


def run_full_evaluation(
    df: pd.DataFrame,
    splits: dict[str, list[str]],
    cfg: Any,
    root: Path,
    debug: bool = False,
) -> None:
    """Generate all remaining evaluation tables (T1, T4, T5) and figures (F1, F2, F4, F5, F6, F7, F8, F10)."""
    logger.info("Running full evaluation suite …")

    if "enrol_key" not in df.columns:
        df["enrol_key"] = df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)

    # Table T1: Dataset Statistics
    t1_rows = []
    for (m, p), grp in df.groupby(["code_module", "code_presentation"]):
        enrols = grp.groupby("enrol_key").first()
        n_enr = len(enrols)
        n_with = int((enrols["y_eventual"] == 1).sum())
        t1_rows.append({
            "Module": m,
            "Presentation": p,
            "Enrolments": n_enr,
            "Student_Weeks": len(grp),
            "Withdrawals": n_with,
            "Withdrawal_Rate": round(n_with / max(1, n_enr), 4),
        })
    t1_df = pd.DataFrame(t1_rows)
    _save_table(t1_df, root, "T1_dataset_statistics")

    # Figure F1: Class Balance
    fig, ax = plt.subplots(figsize=(6, 4))
    res_counts = df.groupby("enrol_key")["final_result"].first().value_counts()
    ax.bar(res_counts.index, res_counts.values, color=["#008080", "#2E8B57", "#FFA500", "#FF6B6B"][:len(res_counts)])
    ax.set_title("Cohort Final Result Distribution")
    ax.set_ylabel("Number of Enrolments")
    _save_figure(fig, root, "F1_class_balance")

    # Figure F2: Weekly Activity Curves (Withdrawers vs Persisters)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    act_df = df.groupby(["week", "y_eventual"])["beh__clicks_w"].mean().reset_index()
    for y_val, label, color in [(1, "Withdrawn", "#FF6B6B"), (0, "Persisted", "#008080")]:
        sub = act_df[act_df["y_eventual"] == y_val]
        ax.plot(sub["week"], sub["beh__clicks_w"], label=label, color=color, lw=2.2)
    ax.set_xlabel("Course Week")
    ax.set_ylabel("Mean Weekly Clicks")
    ax.set_title("Weekly Activity Trajectory: Withdrawers vs. Persisters")
    ax.legend()
    _save_figure(fig, root, "F2_weekly_activity_curves")

    # Load test predictions
    pred_path = root / cfg.paths.artifacts / "predictions" / "test_predictions.parquet"
    if not pred_path.exists():
        logger.warning("Test predictions parquet not found — skipping test-dependent figures")
        return

    test_pred_df = pd.read_parquet(pred_path)
    # Merge with static/audit info from df for fairness & earliness
    extra_cols = [c for c in df.columns if c.startswith("audit_") or c in ("withdraw_day", "withdraw_day_imputed")]
    if extra_cols:
        sub_info = df[["code_module", "code_presentation", "id_student", "week"] + extra_cols].drop_duplicates()
        test_pred_df = test_pred_df.merge(sub_info, on=["code_module", "code_presentation", "id_student", "week"], how="left")

    tau = cfg.alerts.target_precision  # fallback or loaded threshold

    # 1. Earliness & Table T4
    earliness_res = compute_earliness_metrics(
        test_pred_df,
        tau=0.5,
        early_weeks=cfg.eval.early_recall_weeks,
        prob_col="risk_raw",
    )
    with open(root / cfg.paths.artifacts / "metrics" / "earliness.json", "w") as f:
        json.dump(earliness_res, f, indent=2)

    t4_rows = [{
        "Metric": "Median Lead Time (weeks)",
        "Value": f"{earliness_res['lead_time_median']:.1f} (IQR: {earliness_res['lead_time_q25']:.1f}–{earliness_res['lead_time_q75']:.1f})",
    }, {
        "Metric": "Alerted >= 2 Weeks Early",
        "Value": f"{earliness_res['pct_lead_ge_2wks']:.1f}%",
    }, {
        "Metric": "Alerted >= 4 Weeks Early",
        "Value": f"{earliness_res['pct_lead_ge_4wks']:.1f}%",
    }, {
        "Metric": "Precision-at-Alert",
        "Value": f"{earliness_res['precision_at_alert']:.3f}",
    }, {
        "Metric": "Cumulative False Alarm Rate",
        "Value": f"{earliness_res['cum_false_alarm_rate']:.3f}",
    }]
    for k, val in earliness_res.get("early_recalls", {}).items():
        t4_rows.append({"Metric": k.replace("_", " ").title(), "Value": f"{val * 100:.1f}%"})
    t4_df = pd.DataFrame(t4_rows)
    _save_table(t4_df, root, "T4_earliness_summary")

    # Figure F5: Cumulative Recall Curve & Figure F6: Lead Time Histogram
    lead_times = earliness_res.get("lead_times", [])
    if lead_times:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(lead_times, bins=12, color="#008080", edgecolor="black", alpha=0.8)
        ax.axvline(np.median(lead_times), color="#FF6B6B", linestyle="--", lw=2, label=f"Median: {np.median(lead_times):.1f} wks")
        ax.set_xlabel("Lead Time (Weeks Before Withdrawal)")
        ax.set_ylabel("Number of At-Risk Students")
        ax.set_title("Early-Warning Lead Time Distribution")
        ax.legend()
        _save_figure(fig, root, "F6_lead_time_histogram")

    # Figure F7: Calibration Reliability Diagram
    y_test_true = test_pred_df["y_eventual"].values
    y_test_prob = test_pred_df["risk_calibrated"].values if "risk_calibrated" in test_pred_df.columns else test_pred_df["risk_raw"].values
    cal_data = compute_calibration_curve_data(y_test_true, y_test_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(cal_data["prob_pred"], cal_data["prob_true"], "s-", color="#008080", label=f"Calibrated (ECE={cal_data['ece']:.3f})")
    ax.set_xlabel("Mean Predicted Risk Probability")
    ax.set_ylabel("Fraction of Withdrawals")
    ax.set_title("Calibration Curve (Reliability Diagram)")
    ax.legend()
    _save_figure(fig, root, "F7_calibration")

    # 2. Fairness Audit & Table T5
    fairness_res = run_fairness_audit(
        test_pred_df,
        attrs=cfg.eval.fairness_attrs,
        prob_col="risk_raw",
        label_col="y_eventual",
        tau=0.5,
    )
    with open(root / cfg.paths.artifacts / "metrics" / "fairness.json", "w") as f:
        json.dump(fairness_res, f, indent=2)

    t5_df = pd.DataFrame(fairness_res.get("summary_table", []))
    _save_table(t5_df, root, "T5_fairness_summary")

    # Figure F8: Fairness Heatmap
    if len(t5_df) > 0:
        fig, ax = plt.subplots(figsize=(7, 4))
        heat_data = t5_df.set_index("attribute")[["dp_diff", "eo_diff", "tpr_gap", "fpr_gap"]]
        sns.heatmap(heat_data, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax, cbar=True)
        ax.set_title("Fairness Audit Disparity Gaps across Demographic Attributes")
        _save_figure(fig, root, "F8_fairness_heatmap")

    # Figure F4: Per-week PR-AUC
    week_metrics_df = compute_per_week_metrics(test_pred_df, prob_col="risk_raw", label_col="y_eventual")
    if len(week_metrics_df) > 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(week_metrics_df["week"], week_metrics_df["pr_auc"], "o-", color="#008080", lw=2, label="XGBoost (Snapshot)")
        ax.set_xlabel("Course Week")
        ax.set_ylabel("PR-AUC")
        ax.set_title("Detection Performance Across Semester Weeks")
        ax.set_ylim(0, 1.05)
        ax.legend()
        _save_figure(fig, root, "F4_per_week_prauc")

    logger.info("✓ Full evaluation report complete")
