"""Build and load the versioned analysis table (docs/mining/PLAN.md §6.2)."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from sepsis_mining.config import EXPORTS, HORIZON, MINING_DATA, ROOT, config_hash
from sepsis_mining.features import EXPORT_COLUMNS, raw_columns, raw_features
from sepsis_mining.runs import git_state
from sepsis_mining.targets import add_targets

# meta_split_hospital_holdout is left out on purpose: its validation and test parts contain all
# test patients of the main split (see PLAN.md §6.2). Hospital experiments use split x hospital.
_KEYS = {
    "patient_id": "patient_id", "iculos": "hour", "meta_hospital": "hospital",
    "meta_split_random": "split", "meta_cv_fold": "cv_fold", "label_sepsis": "sepsis_label",
    "label_utility_if_positive": "u_pos", "label_utility_if_negative": "u_neg",
}  # fmt: skip


def latest_export() -> Path:
    exports = sorted(EXPORTS.glob("v*/manifest.json"))
    if not exports:
        raise FileNotFoundError(f"no export in {EXPORTS}; run `sepsis run-all` first")
    return exports[-1].parent


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_table(export: Path, locf: str = "capped") -> pl.DataFrame:
    df = (
        pl.scan_parquet(export / "ml_features_patient_hour", hive_partitioning=False)
        .select([pl.col(a).alias(b) for a, b in _KEYS.items()] + [pl.col(EXPORT_COLUMNS)])
        .collect()
        .sort("patient_id", "hour")
    )
    df = add_targets(raw_features(df, locf))
    return df.select(
        *_KEYS.values(),
        "T", "first_hour", "last_hour", "prevalent",
        "y_window", "in_window", "y_hazard", "in_risk", "sirs",
        *raw_columns(),
    )  # fmt: skip


def data_version(export: Path, locf: str) -> str:
    # The feature and target code is part of the version, so changed code never reuses old data.
    here = Path(__file__)
    code = [file_hash(here.with_name(f"{n}.py")) for n in ("data", "features", "targets")]
    key = {"manifest": file_hash(export / "manifest.json"), "locf": locf, "code": code}
    return f"{export.name}_{locf}_{config_hash(key)}"


def load_table(locf: str = "capped", export: Path | None = None) -> tuple[pl.DataFrame, str]:
    """The analysis table and its version; built on first use, never overwritten."""
    export = export or latest_export()
    version = data_version(export, locf)
    folder = MINING_DATA / version
    path = folder / "analysis.parquet"
    if not (folder / "metadata.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        df = build_table(export, locf)
        df.write_parquet(path, compression="zstd")
        manifest: dict[str, Any] = json.loads((export / "manifest.json").read_text())
        raw_manifest = ROOT / "data" / "raw" / "manifest.parquet"
        metadata = {
            "version": version,
            "created_at": datetime.now(UTC).isoformat(),
            **git_state(),
            "export": export.name,
            "export_manifest_sha256": file_hash(export / "manifest.json"),
            "raw_manifest_sha256": file_hash(raw_manifest) if raw_manifest.exists() else None,
            "split_seed": manifest["split_seed"],
            "config": {"locf": locf, "horizon_hours": HORIZON},
            "rows": df.height,
            "patients": df["patient_id"].n_unique(),
        }
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return pl.read_parquet(path), version
