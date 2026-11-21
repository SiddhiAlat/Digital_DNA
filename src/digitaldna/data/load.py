"""Load raw OULAD CSVs with explicit dtypes and detect synthetic vs real."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

IS_SYNTHETIC: bool = False  # module-level flag set by load_raw_tables()

# ---------------------------------------------------------------------------
# Explicit dtypes per table
# ---------------------------------------------------------------------------

DTYPES: dict[str, dict[str, type | str]] = {
    "courses": {"code_module": str, "code_presentation": str, "module_presentation_length": "Int64"},
    "assessments": {
        "code_module": str,
        "code_presentation": str,
        "id_assessment": "Int64",
        "assessment_type": str,
        "weight": float,
    },
    "studentInfo": {
        "code_module": str,
        "code_presentation": str,
        "id_student": "Int64",
        "gender": str,
        "region": str,
        "highest_education": str,
        "imd_band": str,
        "age_band": str,
        "num_of_prev_attempts": "Int64",
        "studied_credits": "Int64",
        "disability": str,
        "final_result": str,
    },
    "studentRegistration": {
        "code_module": str,
        "code_presentation": str,
        "id_student": "Int64",
        "date_registration": "Int64",
    },
    "vle": {
        "id_site": "Int64",
        "code_module": str,
        "code_presentation": str,
        "activity_type": str,
    },
    "studentVle": {
        "code_module": str,
        "code_presentation": str,
        "id_student": "Int64",
        "id_site": "Int64",
        "date": "Int64",
        "sum_click": "Int64",
    },
    "studentAssessment": {
        "id_assessment": "Int64",
        "id_student": "Int64",
        "date_submitted": "Int64",
        "is_banked": "Int64",
        "score": float,
    },
}

FLOAT_COLS: dict[str, list[str]] = {
    "assessments": ["date"],
    "studentRegistration": ["date_unregistration"],
    "vle": ["week_from", "week_to"],
}


def load_raw_tables(raw_dir: Path | str) -> dict[str, pd.DataFrame]:
    """Load all OULAD CSV tables from raw_dir.

    Auto-detects synthetic files (suffix _synthetic.csv).
    Sets module-level IS_SYNTHETIC flag.
    """
    global IS_SYNTHETIC

    raw_dir = Path(raw_dir)
    table_names = ["courses", "assessments", "studentInfo", "studentRegistration", "vle", "studentVle", "studentAssessment"]
    tables: dict[str, pd.DataFrame] = {}

    # Check for synthetic suffix
    synthetic_detected = any(raw_dir.glob("*_synthetic.csv"))
    IS_SYNTHETIC = synthetic_detected
    if synthetic_detected:
        logger.info("Synthetic OULAD data detected")
    else:
        logger.info("Real OULAD data detected")

    for name in table_names:
        # Try real first, then synthetic
        candidates = [
            raw_dir / f"{name}.csv",
            raw_dir / f"{name}_synthetic.csv",
        ]
        found = None
        for c in candidates:
            if c.exists():
                found = c
                break
        if found is None:
            raise FileNotFoundError(f"Table {name} not found in {raw_dir}. Run build-data to generate synthetic data.")

        df = _read_csv_safe(found, name)
        tables[name] = df
        logger.debug("  loaded %s: %d rows", name, len(df))

    return tables


def _read_csv_safe(path: Path, name: str) -> pd.DataFrame:
    """Read CSV with explicit dtypes and handle float columns separately."""
    dtype = {k: v for k, v in DTYPES.get(name, {}).items()}
    # Float cols with potential NaN need dtype=float (not Int64)
    float_cols = FLOAT_COLS.get(name, [])
    for col in float_cols:
        dtype.pop(col, None)

    df = pd.read_csv(path, dtype=dtype, low_memory=False)

    # Cast float cols
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_processed(root: Path, cfg: object) -> tuple[pd.DataFrame, dict]:
    """Load student_week.parquet and splits.json."""
    processed_dir = root / cfg.paths.processed  # type: ignore[attr-defined]
    parquet_path = processed_dir / "student_week.parquet"
    splits_path = processed_dir / "splits.json"

    if not parquet_path.exists():
        raise FileNotFoundError(f"{parquet_path} not found — run `python -m digitaldna.cli build-data` first")
    if not splits_path.exists():
        raise FileNotFoundError(f"{splits_path} not found — run `python -m digitaldna.cli build-data` first")

    df = pd.read_parquet(parquet_path)
    if "enrol_key" not in df.columns:
        df["enrol_key"] = (
            df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)
        )
    with open(splits_path) as f:
        splits = json.load(f)

    logger.info("Loaded student_week.parquet: %d rows, splits: %s", len(df), {k: len(v) for k, v in splits.items()})
    return df, splits
