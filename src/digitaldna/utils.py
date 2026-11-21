"""Utility functions: seeding, logging, IO helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger with timestamp formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Git hash helper
# ---------------------------------------------------------------------------

def get_git_hash() -> str:
    """Return short git hash or 'unknown'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Config hash
# ---------------------------------------------------------------------------

def config_hash(cfg_dict: dict[str, Any]) -> str:
    """MD5 hash of a config dict for artifact provenance."""
    s = json.dumps(cfg_dict, sort_keys=True, default=str)
    return hashlib.md5(s.encode()).hexdigest()[:8]  # noqa: S324


# ---------------------------------------------------------------------------
# Artifact metadata writer
# ---------------------------------------------------------------------------

def save_artifact_metadata(
    path: str | Path,
    metrics: dict[str, Any],
    cfg: Any,
    seed: int | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save metrics + provenance JSON alongside an artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "git_hash": get_git_hash(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": seed,
        "metrics": metrics,
    }
    if extra:
        record.update(extra)
    # config — handle both dict and pydantic model
    try:
        record["config"] = cfg.model_dump()
    except AttributeError:
        record["config"] = dict(cfg)
    with open(path, "w") as f:
        json.dump(record, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def ensure_dirs(*paths: str | Path) -> None:
    """Create directories if they do not exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)
