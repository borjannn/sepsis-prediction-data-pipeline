"""The prediction file: the contract between models and evaluation (PLAN.md §6.3)."""

from pathlib import Path

import numpy as np
import polars as pl

RISK_TYPES = ("window_6h", "hazard_1h", "frozen_6h", "rule")
COLUMNS = (
    "patient_id", "hour", "true_label", "predicted_risk", "risk_type", "binary_alarm",
    "threshold", "policy", "model_name", "feature_set", "fit_window", "split", "run_id",
)  # fmt: skip


def prediction_frame(
    table: pl.DataFrame,
    risk: np.ndarray,
    alarm: np.ndarray,
    *,
    risk_type: str,
    threshold: float,
    policy: str,
    model_name: str,
    feature_set: str,
    fit_window: str,
    split: str,
    run_id: str,
) -> pl.DataFrame:
    if risk_type not in RISK_TYPES:
        raise ValueError(f"unknown risk type {risk_type!r}")
    return table.select(
        "patient_id",
        "hour",
        true_label=pl.col("sepsis_label").cast(pl.Int8),
        predicted_risk=pl.Series(risk, dtype=pl.Float64),
        risk_type=pl.lit(risk_type),
        binary_alarm=pl.Series(np.asarray(alarm), dtype=pl.Int8, strict=False),
        threshold=pl.lit(float(threshold)),
        policy=pl.lit(policy),
        model_name=pl.lit(model_name),
        feature_set=pl.lit(feature_set),
        fit_window=pl.lit(fit_window),
        split=pl.lit(split),
        run_id=pl.lit(run_id),
    )


def validate(predictions: pl.DataFrame, table: pl.DataFrame) -> None:
    """Every hour of every patient of the scored split, once, with a valid risk."""
    missing = set(COLUMNS) - set(predictions.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    keys = ["patient_id", "hour"]
    if predictions.select(keys).is_duplicated().any():
        raise ValueError("duplicate patient-hours")
    expected = table.filter(pl.col("split") == predictions["split"][0]).select(keys)
    absent = expected.join(predictions, on=keys, how="anti").height
    if predictions.height != expected.height or absent:
        raise ValueError(f"{predictions.height} rows, expected every one of {expected.height}")
    risk = predictions["predicted_risk"]
    if risk.null_count() or not risk.is_between(0, 1).all():  # NaN is not between 0 and 1
        raise ValueError("predicted_risk must be between 0 and 1 and never missing")


def write_predictions(predictions: pl.DataFrame, table: pl.DataFrame, path: Path) -> Path:
    validate(predictions, table)
    predictions.select(COLUMNS).write_parquet(path, compression="zstd")
    return path
