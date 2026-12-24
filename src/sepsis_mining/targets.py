"""Event time, risk set and prediction targets (decisions D1-D7 in docs/mining/PLAN.md).

All rows are patient-hours; hours are contiguous within a patient. The columns added here
(T, first_hour, last_hour, ...) use the whole record. They define targets and eligible rows and
must never be used as features.
"""

import numpy as np
import polars as pl

from sepsis_mining.config import FIRST_WINDOW, HORIZON

GROUP_EDGES = (6, 12, 24, 48, 59)  # last hour of each baseline group but the final one (D7)
GROUP_NAMES = ("0-6 h", "7-12 h", "13-24 h", "25-48 h", "49-59 h", "60+ h")
FIT_WINDOWS = ("full", "first48")


def add_targets(df: pl.DataFrame, horizon: int = HORIZON) -> pl.DataFrame:
    """Add T, record limits, both targets and the eligibility masks.

    Needs patient_id, hour, sepsis_label.
    """
    hour, event_time = pl.col("hour"), pl.col("T")
    df = df.with_columns(
        T=pl.when(pl.col("sepsis_label") == 1).then(hour).min().over("patient_id"),
        first_hour=hour.min().over("patient_id"),
        last_hour=hour.max().over("patient_id"),
    ).with_columns(prevalent=(event_time <= pl.col("first_hour")).fill_null(False))

    septic = event_time.is_not_null()
    before_event = ~septic | (hour < event_time)
    # The window of a non-septic patient is fully observed only up to last_hour - horizon.
    complete = septic | (hour + horizon <= pl.col("last_hour"))
    # The first recorded hour cannot contain an event once prevalent patients are removed, so
    # being at risk starts one hour later.
    at_risk = ~pl.col("prevalent") & (hour > pl.col("first_hour"))
    return df.with_columns(
        y_window=(septic & (event_time > hour) & (event_time <= hour + horizon))
        .fill_null(False)
        .cast(pl.Int8),
        in_window=(before_event & complete).fill_null(False),
        y_hazard=(septic & (hour == event_time)).fill_null(False).cast(pl.Int8),
        in_risk=(at_risk & (~septic | (hour <= event_time))).fill_null(False),
    )


def eligible(df: pl.DataFrame, target: str, fit_window: str = "full") -> np.ndarray:
    """Rows on which a target is defined, as a boolean mask.

    target: 'window' or 'hazard'. In `first48` everybody is censored at hour 48.
    """
    if fit_window not in FIT_WINDOWS:
        raise ValueError(f"unknown fit window {fit_window!r}")
    mask = df[{"window": "in_window", "hazard": "in_risk"}[target]].to_numpy()
    if fit_window == "first48":
        last = FIRST_WINDOW - (HORIZON if target == "window" else 0)
        mask = mask & (df["hour"].to_numpy() <= last)
    return mask


def time_group(hour: np.ndarray, fit_window: str = "full") -> np.ndarray:
    """Index of the ICU-time baseline group. `first48` models reuse 25-48 h from hour 49 on."""
    group = np.searchsorted(GROUP_EDGES, hour, side="left")
    return np.minimum(group, 3) if fit_window == "first48" else group


def n_groups(fit_window: str) -> int:
    return 4 if fit_window == "first48" else len(GROUP_NAMES)
