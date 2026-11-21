"""Training loop for DigitalDNANet with multi-seed execution and masked BCE loss (Section 8.2)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from digitaldna.models.dataset import StudentSequenceDataset, collate_student_batch
from digitaldna.models.dna_net import DigitalDNANet

logger = logging.getLogger(__name__)


def compute_masked_metrics(
    model: DigitalDNANet,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute PR-AUC and ROC-AUC over valid (mask==1) student-weeks."""
    model.eval()
    all_logits = []
    all_targets = []

    with torch.no_grad():
        for xa, xb, xe, xs, y, m in loader:
            xa, xb, xe, xs, y, m = (
                xa.to(device), xb.to(device), xe.to(device), xs.to(device), y.to(device), m.to(device)
            )
            logits, _ = model(xa, xb, xe, xs)
            valid_mask = m == 1.0
            if valid_mask.sum() > 0:
                all_logits.append(logits[valid_mask].cpu())
                all_targets.append(y[valid_mask].cpu())

    if not all_logits:
        return 0.0, 0.0, np.array([]), np.array([])

    flat_logits = torch.cat(all_logits).numpy()
    flat_targets = torch.cat(all_targets).numpy()
    probs = 1.0 / (1.0 + np.exp(-flat_logits))

    if len(np.unique(flat_targets)) < 2:
        return 0.0, 0.0, probs, flat_targets

    pr_auc = float(average_precision_score(flat_targets, probs))
    roc_auc = float(roc_auc_score(flat_targets, probs))
    return pr_auc, roc_auc, probs, flat_targets


def train_single_seed(
    train_dataset: StudentSequenceDataset,
    val_dataset: StudentSequenceDataset,
    test_dataset: StudentSequenceDataset,
    d_acad: int,
    d_beh: int,
    d_eng: int,
    d_static: int,
    cfg: Any,
    seed: int,
    pos_weight_val: float,
    device: torch.device,
) -> dict[str, Any]:
    """Train DigitalDNANet for one seed with early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    batch_size = 64 if getattr(cfg, "debug", False) else cfg.model.dna_net.batch_size
    max_epochs = 2 if getattr(cfg, "debug", False) else cfg.model.dna_net.epochs
    patience = 3 if getattr(cfg, "debug", False) else cfg.model.dna_net.patience

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_student_batch)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_student_batch)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_student_batch)

    model = DigitalDNANet(
        d_acad=d_acad,
        d_beh=d_beh,
        d_eng=d_eng,
        d_static=d_static,
        enc=cfg.model.dna_net.enc_dim,
        hid=cfg.model.dna_net.hidden,
        drop=cfg.model.dna_net.dropout,
        modality_dropout=cfg.model.dna_net.modality_dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.model.dna_net.lr,
        weight_decay=cfg.model.dna_net.weight_decay,
    )
    pos_w = torch.tensor([pos_weight_val], device=device)

    best_val_prauc = -1.0
    best_weights = None
    no_improve_count = 0

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for xa, xb, xe, xs, y, m in train_loader:
            xa, xb, xe, xs, y, m = (
                xa.to(device), xb.to(device), xe.to(device), xs.to(device), y.to(device), m.to(device)
            )
            optimizer.zero_grad()
            logits, _ = model(xa, xb, xe, xs)
            loss_el = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_w)
            loss = (loss_el * m).sum() / m.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        val_prauc, val_rocauc, _, _ = compute_masked_metrics(model, val_loader, device)

        if val_prauc > best_val_prauc:
            best_val_prauc = val_prauc
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                logger.debug("Early stopping at epoch %d (patience %d)", epoch, patience)
                break

    # Evaluate best model on test
    if best_weights is not None:
        model.load_state_dict(best_weights)

    test_prauc, test_rocauc, _, _ = compute_masked_metrics(model, test_loader, device)

    return {
        "seed": seed,
        "best_val_prauc": float(best_val_prauc),
        "test_prauc": float(test_prauc),
        "test_rocauc": float(test_rocauc),
        "model_state": best_weights,
    }


def train_dna_net(
    df: pd.DataFrame,
    splits: dict[str, list[str]],
    cfg: Any,
    feature_set: str = "all",
    label_col: str = "y_eventual",
    root: Path | None = None,
) -> dict[str, Any]:
    """Train DigitalDNANet across multiple seeds and return aggregate metrics."""
    t0 = time.time()
    device = torch.device("cpu")

    acad_cols = [c for c in df.columns if c.startswith("acad__")]
    beh_cols = [c for c in df.columns if c.startswith("beh__")]
    eng_cols = [c for c in df.columns if c.startswith("eng__")]
    static_cols = [c for c in df.columns if c.startswith("ctx__")]

    train_ds = StudentSequenceDataset(df, splits["train"], acad_cols, beh_cols, eng_cols, static_cols, max_week=cfg.data.max_week, label_col=label_col)
    val_ds = StudentSequenceDataset(df, splits["val"], acad_cols, beh_cols, eng_cols, static_cols, max_week=cfg.data.max_week, label_col=label_col, train_stats=train_ds.train_stats)
    test_ds = StudentSequenceDataset(df, splits["test"], acad_cols, beh_cols, eng_cols, static_cols, max_week=cfg.data.max_week, label_col=label_col, train_stats=train_ds.train_stats)

    # Class balance weight
    train_labels = df[df["enrol_key"].isin(splits["train"])][label_col].values
    n_pos = int(train_labels.sum())
    n_neg = len(train_labels) - n_pos
    pos_weight_val = float(n_neg / max(1, n_pos))

    seeds = [cfg.seed] if getattr(cfg, "debug", False) else cfg.runs.seeds[:3]
    seed_runs = []

    for seed in seeds:
        logger.info("Training DigitalDNANet (seed=%d) …", seed)
        res = train_single_seed(
            train_ds, val_ds, test_ds,
            len(acad_cols), len(beh_cols), len(eng_cols), len(static_cols),
            cfg, seed, pos_weight_val, device,
        )
        seed_runs.append(res)
        logger.info("  Seed %d: Val PR-AUC=%.4f, Test PR-AUC=%.4f", seed, res["best_val_prauc"], res["test_prauc"])

    test_praucs = [r["test_prauc"] for r in seed_runs]
    mean_prauc = float(np.mean(test_praucs))
    std_prauc = float(np.std(test_praucs))

    duration = time.time() - t0

    result = {
        "exp_id": "E9_dna_net",
        "model": "dna_net",
        "feature_set": feature_set,
        "label_col": label_col,
        "mean_prauc": mean_prauc,
        "std_prauc": std_prauc,
        "test_prauc": mean_prauc,
        "test_rocauc": float(np.mean([r["test_rocauc"] for r in seed_runs])),
        "seeds": seeds,
        "seed_runs": [{k: v for k, v in r.items() if k != "model_state"} for r in seed_runs],
        "training_time_sec": duration,
    }

    if root is not None:
        models_dir = root / cfg.paths.artifacts / "models"
        metrics_dir = root / cfg.paths.artifacts / "metrics"
        models_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        # Save best seed checkpoint
        best_run = max(seed_runs, key=lambda r: r["test_prauc"])
        torch.save(best_run["model_state"], models_dir / "dna_net_best.pt")

        with open(metrics_dir / "E9_dna_net.json", "w") as f:
            json.dump(result, f, indent=2)

    return result
