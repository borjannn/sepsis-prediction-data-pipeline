"""Model wrappers: preprocessing + baseline groups + fitted coefficients in one object."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from sepsis_mining.features import FEATURE_SETS, Feature
from sepsis_mining.hazard import HazardFit, fit_hazard, hazard
from sepsis_mining.preprocess import Preprocessor
from sepsis_mining.risk import frozen_risk
from sepsis_mining.targets import GROUP_NAMES, eligible, n_groups, time_group


@dataclass
class LinearModel:
    """Binary regression on ICU-time groups and features, for either target.

    target 'hazard' gives the discrete-time hazard model, 'window' the dynamic logistic model.
    """

    prep: Preprocessor
    fit: HazardFit
    target: str
    fit_window: str
    use_time: bool = True

    @property
    def n_baseline(self) -> int:
        return n_groups(self.fit_window) if self.use_time else 1

    @property
    def alpha(self) -> np.ndarray:
        return self.fit.coef[: self.n_baseline]

    @property
    def beta(self) -> np.ndarray:
        return self.fit.coef[self.n_baseline :]

    def eta_x(self, rows: pl.DataFrame) -> np.ndarray:
        if not self.prep.features:
            return np.zeros(rows.height)
        return self.prep.transform(rows) @ self.beta

    def predict(self, rows: pl.DataFrame) -> np.ndarray:
        """Risk for every row, also those outside the training target (needed for scoring)."""
        group = self._group(rows["hour"].to_numpy())
        return hazard(self.alpha[group] + self.eta_x(rows), self.fit.link)

    def frozen(self, rows: pl.DataFrame) -> np.ndarray:
        """6-hour risk from the hazard with features held at their current values (D25)."""
        if self.target != "hazard":
            raise ValueError("frozen risk needs a hazard model")
        return frozen_risk(
            self.eta_x(rows), self.alpha, rows["hour"].to_numpy(),
            link=self.fit.link, fit_window=self.fit_window,
        )  # fmt: skip

    def _group(self, hour: np.ndarray) -> np.ndarray:
        return time_group(hour, self.fit_window) if self.use_time else np.zeros(len(hour), int)


def design(rows: pl.DataFrame, prep: Preprocessor, fit_window: str, use_time: bool = True):
    """[baseline indicators | standardised features], column names, number of baselines."""
    if use_time:
        g = n_groups(fit_window)
        base = np.eye(g)[time_group(rows["hour"].to_numpy(), fit_window)]
        names = [f"ICU {n}" for n in GROUP_NAMES[:g]]
    else:
        base, names = np.ones((rows.height, 1)), ["intercept"]
    X = np.hstack([base, prep.transform(rows)]) if prep.features else base
    return X, names + prep.names, base.shape[1]


def fit_linear(
    train: pl.DataFrame,
    *,
    target: str,
    features: str | tuple[Feature, ...] = "values",
    fit_window: str = "full",
    link: str = "logit",
    ridge: float = 0.0,
    use_time: bool = True,
    clip: tuple[float, float] | None = (0.01, 0.99),
    mask: np.ndarray | None = None,
    y: np.ndarray | None = None,
    cluster: bool = True,
    prep: Preprocessor | None = None,
) -> LinearModel:
    """Fit on the eligible rows of `train`. Preprocessing is fitted on the same rows.

    mask / y override the default eligible rows and target (sensitivity checks, experiments).
    prep: reuse a fitted preprocessor instead of fitting one.
    """
    spec = FEATURE_SETS[features] if isinstance(features, str) else features
    mask = eligible(train, target, fit_window) if mask is None else mask
    y = train[f"y_{target}"].to_numpy() if y is None else y
    rows = train.filter(pl.Series(mask))
    prep = prep or Preprocessor(spec, clip=clip).fit(rows)
    X, names, n_baseline = design(rows, prep, fit_window, use_time)
    fit = fit_hazard(
        X, y[mask], names, link=link, ridge=ridge, n_baseline=n_baseline,
        clusters=rows["patient_id"].to_numpy() if cluster else None,
    )  # fmt: skip
    return LinearModel(prep, fit, target, fit_window, use_time)
