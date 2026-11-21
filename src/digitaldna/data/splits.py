"""Grouped student split: 70/15/15 by id_student, stratified by y_eventual."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

logger = logging.getLogger(__name__)


def make_splits(df: pd.DataFrame, cfg: Any, seed: int = 42) -> dict[str, list[str]]:
    """Create train/val/test splits grouped by id_student.

    Returns a dict mapping split name → list of enrolment keys (as strings).
    An enrolment key is "{code_module}_{code_presentation}_{id_student}".
    """
    # Create enrolment-level DataFrame (one row per enrolment)
    enrol = df.groupby(["code_module", "code_presentation", "id_student"]).agg(
        y_eventual=("y_eventual", "max")
    ).reset_index()
    enrol["enrol_key"] = (
        enrol["code_module"] + "_" + enrol["code_presentation"] + "_" + enrol["id_student"].astype(str)
    )

    # Group by id_student (a student can appear in multiple presentations)
    student_ids = enrol["id_student"].values
    y = enrol["y_eventual"].values

    rng = np.random.default_rng(seed)

    test_size = cfg.splits.test_size
    val_size = cfg.splits.val_size

    # First split: train+val vs test
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(enrol, y, groups=student_ids))

    enrol_train_val = enrol.iloc[train_val_idx]
    enrol_test = enrol.iloc[test_idx]

    # Second split: train vs val (val_size relative to full dataset)
    relative_val_size = val_size / (1 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val_size, random_state=seed)
    train_idx_rel, val_idx_rel = next(
        gss_val.split(enrol_train_val, enrol_train_val["y_eventual"].values, groups=enrol_train_val["id_student"].values)
    )

    enrol_train = enrol_train_val.iloc[train_idx_rel]
    enrol_val = enrol_train_val.iloc[val_idx_rel]

    splits = {
        "train": enrol_train["enrol_key"].tolist(),
        "val": enrol_val["enrol_key"].tolist(),
        "test": enrol_test["enrol_key"].tolist(),
    }

    # Verify disjoint by student
    train_students = set(enrol_train["id_student"].tolist())
    val_students = set(enrol_val["id_student"].tolist())
    test_students = set(enrol_test["id_student"].tolist())

    assert train_students.isdisjoint(val_students), "Train/val overlap in id_student!"
    assert train_students.isdisjoint(test_students), "Train/test overlap in id_student!"
    assert val_students.isdisjoint(test_students), "Val/test overlap in id_student!"

    logger.info(
        "Splits — train: %d, val: %d, test: %d enrolments (students: %d/%d/%d)",
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
        len(train_students),
        len(val_students),
        len(test_students),
    )

    return splits


def apply_splits(df: pd.DataFrame, splits: dict[str, list[str]]) -> dict[str, pd.DataFrame]:
    """Apply splits to a student-week DataFrame. Returns dict of split DataFrames."""
    df = df.copy()
    df["enrol_key"] = df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)

    result = {}
    for name, keys in splits.items():
        key_set = set(keys)
        result[name] = df[df["enrol_key"].isin(key_set)].copy()

    return result
