"""Configuration loading and validation using Pydantic."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    raw: str = "data/raw/oulad"
    interim: str = "data/interim"
    processed: str = "data/processed"
    artifacts: str = "artifacts"


class DataConfig(BaseModel):
    max_week: int = 38
    horizon_weeks: int = 4
    min_registered_week: int = 0
    use_synthetic_if_missing: bool = True


class FeaturesConfig(BaseModel):
    rolling_windows: list[int] = Field(default_factory=lambda: [2, 4])
    baseline_weeks: int = 3
    include_protected_as_features: bool = False


class SplitsConfig(BaseModel):
    strategy: str = "grouped_student"
    test_size: float = 0.15
    val_size: float = 0.15


class XGBoostConfig(BaseModel):
    n_estimators: int = 400
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8


class DNANetConfig(BaseModel):
    enc_dim: int = 32
    hidden: int = 64
    dropout: float = 0.2
    lr: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 256
    epochs: int = 40
    patience: int = 6
    modality_dropout: float = 0.0


class ModelConfig(BaseModel):
    xgboost: XGBoostConfig = Field(default_factory=XGBoostConfig)
    dna_net: DNANetConfig = Field(default_factory=DNANetConfig)


class AlertsConfig(BaseModel):
    min_consecutive_weeks: int = 2
    target_precision: float = 0.60
    low_max: float = 0.30
    medium_max: float | None = None


class EvalConfig(BaseModel):
    bootstrap_n: int = 500
    early_recall_weeks: list[int] = Field(default_factory=lambda: [3, 5, 8, 12])
    fairness_attrs: list[str] = Field(
        default_factory=lambda: ["gender", "disability", "age_band", "imd_band", "region", "highest_education"]
    )


class RunsConfig(BaseModel):
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44, 45, 46])


class Config(BaseModel):
    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    splits: SplitsConfig = Field(default_factory=SplitsConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    runs: RunsConfig = Field(default_factory=RunsConfig)
    # Debug mode overrides
    debug: bool = False


_CFG_CACHE: dict[str, Config] = {}


def load_config(config_path: str | Path | None = None, debug: bool = False) -> Config:
    """Load config.yaml from path (or find it relative to repo root)."""
    if config_path is None:
        # Find config relative to this file or CWD
        candidates = [
            Path("config/config.yaml"),
            Path(__file__).parent.parent.parent / "config" / "config.yaml",
        ]
        for c in candidates:
            if c.exists():
                config_path = c
                break
        else:
            # Return defaults
            cfg = Config(debug=debug)
            if debug:
                _apply_debug_overrides(cfg)
            return cfg

    cache_key = str(config_path) + str(debug)
    if cache_key in _CFG_CACHE:
        return _CFG_CACHE[cache_key]

    with open(config_path) as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    cfg = Config.model_validate(raw)
    cfg.debug = debug
    if debug:
        _apply_debug_overrides(cfg)

    _CFG_CACHE[cache_key] = cfg
    return cfg


def _apply_debug_overrides(cfg: Config) -> None:
    """Apply debug-mode overrides: smaller data, fewer epochs."""
    cfg.model.xgboost.n_estimators = 20
    cfg.model.dna_net.epochs = 2
    cfg.model.dna_net.patience = 1
    cfg.model.dna_net.batch_size = 64
    cfg.eval.bootstrap_n = 20
    cfg.runs.seeds = [42]
