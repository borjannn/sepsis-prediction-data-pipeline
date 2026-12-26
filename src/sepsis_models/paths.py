"""Where data and results live (all gitignored)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MINING = ROOT / "data" / "mining"
RESULTS = ROOT / "results"
CATALOG = ROOT / "dbt" / "sepsis_dw" / "seeds" / "variable_catalog.csv"
