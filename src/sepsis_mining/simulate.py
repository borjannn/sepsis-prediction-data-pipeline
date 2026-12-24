"""Synthetic patients with a known hazard (docs/mining/PLAN.md, task M2).

The output has the same columns as the analysis table, so the real targets, preprocessing,
models and evaluation code run on it unchanged.
"""

from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from sepsis_mining.features import Feature
from sepsis_mining.targets import add_targets, time_group
from sepsis_mining.utility import hourly_utility

SIM_FEATURES = (
    Feature("x1", "x_1", "identity", "simulated", "X1"),
    Feature("x2", "x_2", "identity", "simulated", "X2"),
    Feature("age", "x_age", "identity", "simulated", "Age"),
)
NULL_FEATURE = Feature("null", "x_null", "identity", "simulated", "No effect")


@dataclass(frozen=True)
class SimParams:
    n: int = 4000
    intercept: float = -5.0
    baseline: tuple[float, ...] = (0.0, -0.2, -0.4, -0.4, -0.2, -0.2)
    b1: float = 0.8
    b2: float = 0.5
    b_age: float = 0.03
    rho: float = 0.9  # correlation of X1 and X2 between neighbouring hours
    discharge: float = 0.025
    late_entry: float = 0.2
    frailty_sd: float = 0.0  # hidden differences between patients
    max_hours: int = 336
    long_stays: str = "keep"  # non-septic stays reaching hour 60: keep / drop / truncate
    observe_prob: float = 1.0  # chance that X1 and X2 are measured in an hour

    def with_(self, **kw) -> "SimParams":
        return replace(self, **kw)

    @property
    def alpha(self) -> np.ndarray:
        return self.intercept + np.array(self.baseline)


def simulate_cohort(p: SimParams, rng: np.random.Generator) -> pl.DataFrame:
    n, hours = p.n, p.max_hours
    age = np.clip(rng.normal(62, 16, n), 18, 100)
    frailty = rng.normal(0, p.frailty_sd, n) if p.frailty_sd else np.zeros(n)
    entry = np.where(rng.random(n) < p.late_entry, rng.integers(2, 7, n), 1)
    # hour of discharge: at least 8 hours, then geometric
    leave = np.minimum(8 + rng.geometric(p.discharge, n) - 1, hours)
    leave = np.maximum(leave, entry + 7)
    longest = int(leave.max())

    def ar1() -> np.ndarray:
        x = np.empty((n, longest), np.float64)
        x[:, 0] = rng.standard_normal(n)
        noise = rng.standard_normal((n, longest)) * np.sqrt(1 - p.rho**2)
        for t in range(1, longest):
            x[:, t] = p.rho * x[:, t - 1] + noise[:, t]
        return x

    x1, x2, x_null = ar1(), ar1(), ar1()
    hour = np.arange(1, longest + 1)
    eta = (p.alpha[time_group(hour)][None, :] + p.b1 * x1 + p.b2 * x2
           + (p.b_age * (age - 62) + frailty)[:, None])  # fmt: skip
    h = 1 / (1 + np.exp(-eta))
    # Nobody has the event in the first recorded hour: patients positive there are excluded
    # from the risk set, so simulating them would only add rows that are never used.
    can_happen = (hour[None, :] > entry[:, None]) & (hour[None, :] <= leave[:, None])
    event = (rng.random(h.shape) < h) & can_happen
    septic = event.any(1)
    T = np.where(septic, event.argmax(1) + 1, 0)
    # As in the real data, a septic record ends at most 9 hours after the first positive label.
    last = np.where(septic, np.minimum(T + 9, longest), leave)
    keep = np.ones(n, bool)
    if p.long_stays == "drop":
        keep = septic | (last < 60)
    elif p.long_stays == "truncate":
        last = np.where(septic, last, np.minimum(last, 59))
    elif p.long_stays != "keep":
        raise ValueError(f"unknown long_stays {p.long_stays!r}")

    present = (hour[None, :] >= entry[:, None]) & (hour[None, :] <= last[:, None]) & keep[:, None]
    i, j = np.nonzero(present)
    row = hour[j] - entry[i]
    u_pos, u_neg = hourly_utility(row, np.where(septic, T - entry + 6.0, np.nan)[i])
    df = pl.DataFrame({
        "patient_id": i, "hour": hour[j],
        "sepsis_label": (septic[i] & (hour[j] >= T[i])).astype(np.int8),
        "u_pos": u_pos, "u_neg": u_neg,
        "x_1": x1[i, j], "x_2": x2[i, j], "x_null": x_null[i, j], "x_age": age[i],
        "true_hazard": h[i, j],
    }).with_columns(pl.col("patient_id").cast(pl.Int32), pl.col("hour").cast(pl.Int32))  # fmt: skip
    if p.observe_prob < 1:
        # keep a value only in some hours, then carry the last one forward
        for c in ("x_1", "x_2"):
            seen = pl.Series(rng.random(df.height) < p.observe_prob)
            df = df.with_columns(pl.when(seen).then(pl.col(c)).alias(c))
        df = df.with_columns(pl.col("x_1", "x_2").forward_fill().over("patient_id"))
    return add_targets(df)


def true_six_hour_risk(
    x1: np.ndarray, x2: np.ndarray, age: np.ndarray, hour: np.ndarray, p: SimParams,
    rng: np.random.Generator, draws: int = 400, horizon: int = 6,
) -> np.ndarray:  # fmt: skip
    """P(event within `horizon` hours | state now), averaging over simulated future paths."""
    a = np.repeat(x1[:, None], draws, 1)
    b = np.repeat(x2[:, None], draws, 1)
    survival, sd = np.ones_like(a), np.sqrt(1 - p.rho**2)
    fixed = p.b_age * (age - 62)
    for k in range(1, horizon + 1):
        a = p.rho * a + sd * rng.standard_normal(a.shape)
        b = p.rho * b + sd * rng.standard_normal(b.shape)
        eta = (p.alpha[time_group(hour + k)] + fixed)[:, None] + p.b1 * a + p.b2 * b
        survival *= 1 - 1 / (1 + np.exp(-eta))
    return 1 - survival.mean(1)
