"""Configuration loader with YAML interpolation and Pydantic validation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


# ── YAML variable interpolation ────────────────────────────────────

_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _resolve(obj: Any, root: dict) -> Any:
    """Recursively resolve ${path.to.key} references in a nested dict."""
    if isinstance(obj, str):
        def _repl(m: re.Match) -> str:
            keys = m.group(1).split(".")
            val = root
            for k in keys:
                val = val[k]
            return str(val)
        return _VAR_RE.sub(_repl, obj)
    if isinstance(obj, dict):
        return {k: _resolve(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve(v, root) for v in obj]
    return obj


def load_config(path: str | Path | None = None) -> dict:
    """Load and resolve the YAML configuration file."""
    if path is None:
        path = Path(__file__).parent / "default.yaml"
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f)
    return _resolve(raw, raw)


# ── Pydantic schema (subset for fast validation) ──────────────────

class ProjectConfig(BaseModel):
    name: str
    version: str
    seed: int = 42


class ImagingEncoderConfig(BaseModel):
    backbone: str = "resnet50"
    pretrained: bool = True
    mri_channels: int = 4
    histo_enabled: bool = True
    histo_backbone: str = "uni"
    patch_size: int = 256
    mri_volume_size: list[int] = Field(default_factory=lambda: [128, 128, 64])
    feature_dim: int = 512


class WorldModelConfig(BaseModel):
    type: str = "neural_ode"
    state_dim: int | str = 256
    num_subspaces: int = 9
    ode_hidden: int = 512
    ode_layers: int = 3
    transformer_heads: int = 8
    transformer_layers: int = 4
    gru_hidden: int = 384


class TrainingStageConfig(BaseModel):
    name: str
    epochs: int
    lr: float
    batch_size: int
    losses: list[dict]
    active_encoders: list[str] | str
    freeze: list[str]


class SurvivorshipTwinConfig(BaseModel):
    """Top-level validated config (partial — extend as needed)."""
    project: ProjectConfig
    class Config:
        extra = "allow"
