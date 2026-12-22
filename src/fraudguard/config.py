"""Configuration loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(_resolve(path), encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(path: str | Path = "config/config.yaml") -> dict[str, Any]:
    return load_yaml(path)


def load_policies(path: str | Path = "config/drift_policies.yaml") -> dict[str, Any]:
    return load_yaml(path)


def resolve_path(path: str | Path) -> Path:
    return _resolve(path)
