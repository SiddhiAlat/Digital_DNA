"""Baseline models: B0 (Dummy), B1 (LogReg), B2 (RF), B3 (XGBoost), B4 (XGB acad-only)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from digitaldna.evaluation.metrics import (
    bootstrap_metric_ci,
    compute_classification_metrics,
)

logger = logging.getLogger(__name__)


def select_feature_columns(df: pd.DataFrame, feature_set: str, include_protected: bool = False) -> list[str]:
    """Select feature columns matching feature_set."""
    all_cols = list(df.columns)

    # Exclude forbidden / leakage / target / key columns
    forbidden = {
        "final_result", "date_unregistration", "withdraw_day", "weeks_to_withdrawal",
        "y_eventual", "y_h4", "enrol_key", "id_student", "code_module", "code_presentation",
        "date_registration", "module_presentation_length", "withdraw_day_imputed",
        "_idx", "_z_acad", "_z_beh", "_z_eng", "clicks_w", "active_days_raw",
        "forum", "quiz", "content", "live", "nav", "other",
    }

    candidates = [c for c in all_cols if c not in forbidden and not c.startswith("_")]

    if feature_set == "acad":
        selected = [c for c in candidates if c.startswith("acad__") or c == "ctx__week"]
    elif feature_set == "beh":
        selected = [c for c in candidates if c.startswith("beh__") or c == "ctx__week"]
    elif feature_set == "eng":
        selected = [c for c in candidates if c.startswith("eng__") or c == "ctx__week"]
    elif feature_set == "acad_beh":
        selected = [c for c in candidates if c.startswith(("acad__", "beh__")) or c == "ctx__week"]
    elif feature_set == "beh_eng":
        selected = [c for c in candidates if c.startswith(("beh__", "eng__")) or c == "ctx__week"]
    elif feature_set == "fusion":
        selected = [c for c in candidates if c.startswith(("acad__", "beh__", "eng__", "ctx__"))]
    elif feature_set in ("all", "dna"):
        selected = [c for c in candidates if c.startswith(("acad__", "beh__", "eng__", "ctx__", "dna__"))]
    elif feature_set == "all_protected":
        selected = [c for c in candidates if c.startswith(("acad__", "beh__", "eng__", "ctx__", "dna__", "audit_"))]
    else:
        # BUG-16 FIX: raise ValueError for unknown feature_set strings instead of silently
        # falling through to an ambiguous default selection.
        raise ValueError(
            f"Unknown feature_set '{feature_set}'. Valid options: "
            "'acad', 'beh', 'eng', 'acad_beh', 'beh_eng', 'fusion', 'all', 'dna', 'all_protected'."
        )

    if not include_protected and feature_set != "all_protected":
        selected = [c for c in selected if not c.startswith("audit_")]

    return sorted(selected)


def _prepare_matrices(
    df: pd.DataFrame,
    splits: dict[str, list[str]],
    feature_cols: list[str],
    label_col: str = "y_eventual",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Prepare train, val, and test matrices."""
    if "enrol_key" not in df.columns:
        df = df.copy()
        df["enrol_key"] = (
            df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)
        )

    train_mask = df["enrol_key"].isin(splits["train"])
    val_mask = df["enrol_key"].isin(splits["val"])
    test_mask = df["enrol_key"].isin(splits["test"])

    X_train = df.loc[train_mask, feature_cols].copy()
    y_train = df.loc[train_mask, label_col].copy()

    X_val = df.loc[val_mask, feature_cols].copy()
    y_val = df.loc[val_mask, label_col].copy()

    X_test = df.loc[test_mask, feature_cols].copy()
    y_test = df.loc[test_mask, label_col].copy()

    return X_train, y_train, X_val, y_val, X_test, y_test


def train_baseline(
    df: pd.DataFrame,
    splits: dict[str, list[str]],
    cfg: Any,
    model_name: str = "xgb",
    feature_set: str = "all",
    label_col: str = "y_eventual",
    root: Path | None = None,
    save_model: bool = True,
    exp_id: str | None = None,
) -> dict[str, Any]:
    """Train a baseline model and compute test metrics."""
    t0 = time.time()
    if "enrol_key" not in df.columns:
        df = df.copy()
        df["enrol_key"] = (
            df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)
        )
    feature_cols = select_feature_columns(
        df,
        feature_set,
        include_protected=(feature_set == "all_protected" or cfg.features.include_protected_as_features),
    )

    X_train, y_train, X_val, y_val, X_test, y_test = _prepare_matrices(
        df, splits, feature_cols, label_col=label_col
    )

    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    pos_weight = float(n_neg / max(1, n_pos))

    # Initialize model
    if model_name == "dummy":
        model = DummyClassifier(strategy="prior")
    elif model_name == "logreg":
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=cfg.seed)),
        ])
    elif model_name == "rf":
        n_trees = 100 if getattr(cfg, "debug", False) else 300
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=n_trees,
                class_weight="balanced_subsample",
                min_samples_leaf=5,
                random_state=cfg.seed,
                n_jobs=-1,
            )),
        ])
    elif model_name in ("xgb", "xgboost"):
        xgb_cfg = cfg.model.xgboost
        n_est = 100 if getattr(cfg, "debug", False) else xgb_cfg.n_estimators
        model = XGBClassifier(
            n_estimators=n_est,
            max_depth=xgb_cfg.max_depth,
            learning_rate=xgb_cfg.learning_rate,
            subsample=xgb_cfg.subsample,
            colsample_bytree=xgb_cfg.colsample_bytree,
            scale_pos_weight=pos_weight,
            random_state=cfg.seed,
            eval_metric="logloss",
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    logger.info("Fitting model %s on %d samples × %d features …", model_name, len(X_train), len(feature_cols))
    model.fit(X_train, y_train)

    # Probabilities
    val_probs = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else np.full(len(X_val), 0.5)
    test_probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else np.full(len(X_test), 0.5)

    # Pick threshold on validation set (precision >= 0.60 or F1 max)
    from digitaldna.models.alerts import select_threshold
    tau = select_threshold(y_val.values, val_probs, target_precision=cfg.alerts.target_precision)

    # Compute validation & test metrics
    val_metrics = compute_classification_metrics(y_val, val_probs, threshold=tau)
    test_metrics = compute_classification_metrics(y_test, test_probs, threshold=tau)

    # Bootstrap CIs for test split
    test_df = df[df["enrol_key"].isin(splits["test"])].copy()
    test_df["risk_raw"] = test_probs
    ci_results = bootstrap_metric_ci(
        test_df,
        prob_col="risk_raw",
        label_col=label_col,
        threshold=tau,
        n_bootstraps=100 if getattr(cfg, "debug", False) else cfg.eval.bootstrap_n,
        seed=cfg.seed,
    )

    duration = time.time() - t0

    result = {
        "exp_id": exp_id or f"{model_name}_{feature_set}",
        "model": model_name,
        "feature_set": feature_set,
        "label_col": label_col,
        "threshold": tau,
        "n_features": len(feature_cols),
        "val_prauc": val_metrics["pr_auc"],
        "val_rocauc": val_metrics["roc_auc"],
        "test_prauc": test_metrics["pr_auc"],
        "test_rocauc": test_metrics["roc_auc"],
        "test_f1": test_metrics["f1"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
        "bootstrap_ci": ci_results,
        "training_time_sec": duration,
        "feature_cols": feature_cols,
    }

    # Save artifacts if root is provided
    if root is not None and save_model:
        models_dir = root / cfg.paths.artifacts / "models"
        metrics_dir = root / cfg.paths.artifacts / "metrics"
        pred_dir = root / cfg.paths.artifacts / "predictions"
        models_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        pred_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        model_file = models_dir / f"{result['exp_id']}.joblib"
        joblib.dump({"model": model, "feature_cols": feature_cols, "threshold": tau}, model_file)

        # Save metrics json
        metrics_file = metrics_dir / f"{result['exp_id']}.json"
        with open(metrics_file, "w") as f:
            json.dump(result, f, indent=2)

        # Save test predictions for the main explainable model (E7 / xgb_all)
        if exp_id in ("E7", "B3", "xgb_all") or (model_name == "xgb" and feature_set == "all"):
            test_pred_df = test_df[["code_module", "code_presentation", "id_student", "week", "y_eventual", "y_h4"]].copy()
            test_pred_df["enrol_key"] = test_df["enrol_key"]
            test_pred_df["risk_raw"] = test_probs

            # Simple probability calibration (isotonic or clip)
            from digitaldna.models.calibrate import calibrate_probabilities
            test_pred_df["risk_calibrated"] = calibrate_probabilities(val_probs, y_val.values, test_probs)

            # Severity band (operational threshold floor of 0.50)
            tau_band = max(float(tau), 0.50)
            test_pred_df["band"] = np.where(
                test_pred_df["risk_calibrated"] >= tau_band, "High",
                np.where(test_pred_df["risk_calibrated"] >= 0.30, "Medium", "Low")
            )
            test_pred_path = pred_dir / "test_predictions.parquet"
            test_pred_df.to_parquet(test_pred_path, index=False)
            logger.info("Saved test predictions to %s", test_pred_path)

    return result


def run_baseline_experiments(
    df: pd.DataFrame,
    splits: dict[str, list[str]],
    cfg: Any,
    root: Path | None = None,
    subset: str = "baselines",
) -> dict[str, dict[str, Any]]:
    """Run ablation experiment grid E0–E8, E15 (Section 9)."""
    results: dict[str, dict[str, Any]] = {}

    grid = [
        ("E0", "dummy", "all", "Eventual Base Rate Floor"),
        ("E1", "xgb", "acad", "Single Signal: Academic Only"),
        ("E2", "xgb", "beh", "Single Signal: Behavioural Only"),
        ("E3", "xgb", "eng", "Single Signal: Engagement Only"),
        ("E4", "xgb", "acad_beh", "Signal Pair: Academic + Behavioural"),
        ("E5", "xgb", "beh_eng", "Signal Pair: Behavioural + Engagement"),
        ("E6", "xgb", "fusion", "Multimodal Fusion (Acad + Beh + Eng + Ctx)"),
        ("E7", "xgb", "all", "Digital DNA (Fusion + Drift & Composite)"),
        ("E8_logreg", "logreg", "all", "Classical Baseline: Logistic Regression"),
        ("E8_rf", "rf", "all", "Classical Baseline: Random Forest"),
    ]

    for exp_id, model_name, feat_set, desc in grid:
        logger.info("Running experiment %s: %s …", exp_id, desc)
        try:
            res = train_baseline(
                df, splits, cfg,
                model_name=model_name,
                feature_set=feat_set,
                label_col="y_eventual",
                root=root,
                save_model=True,
                exp_id=exp_id,
            )
            res["description"] = desc
            results[exp_id] = res
            logger.info("  ✓ %s: PR-AUC=%.4f, ROC-AUC=%.4f", exp_id, res["test_prauc"], res["test_rocauc"])
        except Exception as e:
            logger.exception("Experiment %s failed: %s", exp_id, e)

    return results
