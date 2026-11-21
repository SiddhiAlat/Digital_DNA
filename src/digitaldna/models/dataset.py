"""Sequence Dataset for DigitalDNANet with padded sequences and masking (Section 8.2).

BUG-14 NOTE: All padded tensors are pre-allocated and stored in self.samples in RAM.
For synthetic data (~3k students × 39 weeks × ~50 features) this is ~90 MB, which is fine.
For real OULAD (~32k students), memory usage approaches 1–2 GB — monitor carefully.
A production fix would use memory-mapped arrays (numpy memmap) or lazy per-batch loading.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class StudentSequenceDataset(Dataset):
    """Padded sequence dataset grouping weekly observations by enrolment."""

    def __init__(
        self,
        df: pd.DataFrame,
        enrol_keys: list[str],
        acad_cols: list[str],
        beh_cols: list[str],
        eng_cols: list[str],
        static_cols: list[str],
        max_week: int = 38,
        label_col: str = "y_eventual",
        train_stats: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.max_len = max_week + 1  # weeks 0..max_week
        self.acad_cols = acad_cols
        self.beh_cols = beh_cols
        self.eng_cols = eng_cols
        self.static_cols = static_cols
        self.label_col = label_col

        if "enrol_key" not in df.columns:
            df = df.copy()
            df["enrol_key"] = (
                df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)
            )

        # Filter to requested enrolments
        sub_df = df[df["enrol_key"].isin(enrol_keys)].copy()
        sub_df = sub_df.sort_values(["enrol_key", "week"]).reset_index(drop=True)

        all_num_cols = acad_cols + beh_cols + eng_cols + static_cols

        # Fit or apply train statistics (medians for imputation, mean/std for scaling)
        if train_stats is None:
            self.train_stats = {
                "medians": sub_df[all_num_cols].median().to_dict(),
                "means": sub_df[all_num_cols].mean().to_dict(),
                "stds": sub_df[all_num_cols].std().replace(0, 1.0).fillna(1.0).to_dict(),
            }
        else:
            self.train_stats = train_stats

        # Impute and standardize
        medians = pd.Series(self.train_stats["medians"])
        means = pd.Series(self.train_stats["means"])
        stds = pd.Series(self.train_stats["stds"])

        sub_df[all_num_cols] = sub_df[all_num_cols].fillna(medians)
        sub_df[all_num_cols] = ((sub_df[all_num_cols] - means) / stds).clip(-5.0, 5.0).fillna(0.0)

        # Group into tensors
        self.samples = []
        for key, grp in sub_df.groupby("enrol_key", sort=False):
            len(grp)
            weeks = grp["week"].values.astype(int)

            # Initialize padded arrays
            xa = np.zeros((self.max_len, len(acad_cols)), dtype=np.float32)
            xb = np.zeros((self.max_len, len(beh_cols)), dtype=np.float32)
            xe = np.zeros((self.max_len, len(eng_cols)), dtype=np.float32)
            mask = np.zeros(self.max_len, dtype=np.float32)
            y_arr = np.zeros(self.max_len, dtype=np.float32)

            for i, w in enumerate(weeks):
                if w < self.max_len:
                    xa[w] = grp[acad_cols].iloc[i].values
                    xb[w] = grp[beh_cols].iloc[i].values
                    xe[w] = grp[eng_cols].iloc[i].values
                    mask[w] = 1.0
                    y_arr[w] = float(grp[label_col].iloc[i])

            # Static features from week 0 (or first available)
            xs = grp[static_cols].iloc[0].values.astype(np.float32)

            self.samples.append({
                "enrol_key": key,
                "x_acad": torch.tensor(xa),
                "x_beh": torch.tensor(xb),
                "x_eng": torch.tensor(xe),
                "x_static": torch.tensor(xs),
                "mask": torch.tensor(mask),
                "y": torch.tensor(y_arr),
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_student_batch(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, ...]:
    """Collate batch into padded tensors."""
    x_acad = torch.stack([b["x_acad"] for b in batch])
    x_beh = torch.stack([b["x_beh"] for b in batch])
    x_eng = torch.stack([b["x_eng"] for b in batch])
    x_static = torch.stack([b["x_static"] for b in batch])
    mask = torch.stack([b["mask"] for b in batch])
    y = torch.stack([b["y"] for b in batch])
    return x_acad, x_beh, x_eng, x_static, y, mask
