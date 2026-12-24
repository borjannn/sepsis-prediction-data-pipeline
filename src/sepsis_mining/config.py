"""Paths and YAML run configs. One config file fully defines one run."""

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "exports"
MINING_DATA = ROOT / "data" / "mining"
RESULTS = ROOT / "results"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
CONFIGS = ROOT / "configs"

HORIZON = 6  # hours, window target (D2)
FIRST_WINDOW = 48  # hours, administrative censoring of the `first48` window (D6)


def load_config(name_or_path: str | Path) -> dict[str, Any]:
    path = Path(name_or_path)
    if not path.exists():
        path = CONFIGS / f"{name_or_path}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
