"""Phase 5: ICU stays simulated from a known discrete-time hazard.

The simulated stays go through the project's own make_labels and fit_glm, so a wrong risk set or
target shows up as coefficients that miss the truth. See notebooks/06_models_simulation.ipynb.
"""

import numpy as np
import polars as pl

from sepsis_models.data import make_labels
from sepsis_models.linear import TIME_GROUPS, fit_glm, inverse_link

# Log-odds. ICU-time groups are relative to hours 13-24, as in the real model.
TRUTH = {
    "intercept": -6.0, "icu_1_6h": 1.0, "icu_7_12h": 0.5, "icu_25_48h": 0.2, "icu_49h_plus": 0.8,
    "x1": 0.8, "x2": 0.5, "age": 0.03,
}  # fmt: skip
TERMS = list(TRUTH)


def design(df: pl.DataFrame, x1: str = "x1") -> np.ndarray:
    t = df["ICULOS"].to_numpy()
    groups = [(t > a) & (t <= b) for a, b in TIME_GROUPS.values()]
    age = df["age"].to_numpy() - 62
    return np.column_stack([np.ones(len(t)), *groups, df[x1].to_numpy(), df["x2"].to_numpy(), age])


def simulate(n: int, seed: int, measured: float = 0.3) -> pl.DataFrame:
    """n stays of 24-72 h. x1 drifts hourly, x2 and age are fixed per patient.

    x1_seen is x1 as a hospital would record it: measured in a share of hours, carried forward.
    After the event the label stays 1 until the stay ends, as in the challenge data.
    """
    rng = np.random.default_rng(seed)
    hours = 72
    length = rng.integers(24, hours + 1, n)
    x1 = np.empty((n, hours))
    x1[:, 0] = rng.normal(size=n)
    for t in range(1, hours):
        x1[:, t] = 0.9 * x1[:, t - 1] + np.sqrt(1 - 0.81) * rng.normal(size=n)
    seen = rng.random((n, hours)) < measured
    seen[:, 0] = True
    last = np.maximum.accumulate(np.where(seen, np.arange(hours), 0), axis=1)
    hour = np.tile(np.arange(1, hours + 1), (n, 1))
    keep = hour <= length[:, None]
    df = pl.DataFrame(
        {
            "patient_id": np.repeat([f"s{i:06d}" for i in range(n)], hours)[keep.ravel()],
            "hospital": "A",
            "ICULOS": hour[keep],
            "x1": x1[keep],
            "x1_seen": np.take_along_axis(x1, last, 1)[keep],
            "x2": np.repeat(rng.normal(size=n), hours)[keep.ravel()],
            "age": np.repeat(rng.normal(62, 16, n), hours)[keep.ravel()],
        }
    )
    hazard = inverse_link(design(df) @ np.array(list(TRUTH.values())), "logit")
    event = rng.random(len(df)) < hazard
    return df.with_columns(
        pl.Series("true_hazard", hazard), pl.Series("event", event)
    ).with_columns(
        pl.col("event").cum_max().over("patient_id").cast(pl.Float64).alias("SepsisLabel")
    )


def fit(df: pl.DataFrame, y: np.ndarray, x1: str = "x1") -> tuple[np.ndarray, np.ndarray]:
    """Fit on the rows where y is not NaN. Returns (coefficients, standard errors)."""
    use = ~np.isnan(y)
    return fit_glm(design(df, x1)[use], y[use], ridge=0)


def pipeline_target(df: pl.DataFrame) -> np.ndarray:
    return make_labels(df)["y_hazard"].cast(pl.Float64).to_numpy()
