"""Impute -> clip -> transform -> standardise (D10-D12), fitted on training rows only."""

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from sepsis_mining.features import Feature

NEVER = -1.0  # sentinel for "never measured yet" (D11)

TRANSFORMS = {
    "identity": lambda x, a: x,
    "binary": lambda x, a: x,
    "scale": lambda x, a: x / a,
    "log": lambda x, a: np.log(x),
    "log1p": lambda x, a: np.log1p(x),
    "above": lambda x, a: np.maximum(x - a, 0),
    "below": lambda x, a: np.maximum(a - x, 0),
    "log_above": lambda x, a: np.maximum(np.log(x / a), 0),
    "log_below": lambda x, a: np.maximum(np.log(a / x), 0),
    "since": lambda x, a: np.where(np.isnan(x), NEVER, np.log1p(np.nan_to_num(x))),
    "never": lambda x, a: np.isnan(x).astype(float),
}
UNSCALED = ("binary", "never")  # indicators stay 0/1, so exp(coefficient) is yes vs no


@dataclass
class Preprocessor:
    """Per-feature median, clipping limits, mean and standard deviation."""

    features: tuple[Feature, ...]
    clip: tuple[float, float] | None = (0.01, 0.99)
    params: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]

    def _column(self, df: pl.DataFrame, f: Feature, p: dict[str, float]) -> np.ndarray:
        x = df[f.raw].cast(pl.Float64).to_numpy().copy()
        if f.impute:
            x[np.isnan(x)] = p["median"]
        if "low" in p:
            x = np.clip(x, p["low"], p["high"])
        return TRANSFORMS[f.transform](x, f.arg)

    def fit(self, rows: pl.DataFrame) -> "Preprocessor":
        for f in self.features:
            observed = rows[f.raw].drop_nulls().cast(pl.Float64)
            p: dict[str, float] = {}
            if f.impute:
                p["median"] = observed.median()
            if self.clip and f.transform not in UNSCALED:
                p["low"] = observed.quantile(self.clip[0], "linear")
                p["high"] = observed.quantile(self.clip[1], "linear")
            z = self._column(rows, f, p)
            scaled = f.transform not in UNSCALED
            p["mean"] = float(z.mean()) if scaled else 0.0
            p["std"] = float(z.std()) if scaled else 1.0
            if p["std"] == 0:  # constant in this training set
                p["std"] = 1.0
            self.params[f.name] = p
        return self

    def transform(self, rows: pl.DataFrame, dtype=np.float64) -> np.ndarray:
        out = np.empty((rows.height, len(self.features)), dtype=dtype)
        for j, f in enumerate(self.features):
            p = self.params[f.name]
            out[:, j] = (self._column(rows, f, p) - p["mean"]) / p["std"]
        if not np.isfinite(out).all():
            bad = [n for n, ok in zip(self.names, np.isfinite(out).all(0), strict=True) if not ok]
            raise ValueError(f"non-finite values after preprocessing: {bad}")
        return out

    def scales(self) -> np.ndarray:
        """Divide a standardised coefficient by this to get it per unit of the feature."""
        return np.array([self.params[n]["std"] for n in self.names])
