"""YAML config loading and deep merge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def load_config(
    market: str = "india",
    *,
    portfolio: bool = True,
) -> dict[str, Any]:
    """
    Load layered configuration.

    Args:
        market: ``"india"`` or ``"us"``.
        portfolio: Merge ``config/portfolio.yaml`` when True.

    Merge order: base → market → portfolio.
    """
    cfg = _load_yaml(CONFIG_DIR / "base.yaml")
    cfg = _deep_merge(cfg, _load_yaml(CONFIG_DIR / f"{market}.yaml"))
    if portfolio:
        cfg = _deep_merge(cfg, _load_yaml(CONFIG_DIR / "portfolio.yaml"))
    return cfg
