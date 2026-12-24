"""From hourly hazards to a 6-hour risk, honestly and with leakage (D25, experiment A6)."""

import numpy as np

from sepsis_mining.config import HORIZON
from sepsis_mining.hazard import hazard
from sepsis_mining.targets import time_group


def frozen_risk(
    eta_x: np.ndarray,
    alpha: np.ndarray,
    hour: np.ndarray,
    *,
    link: str = "logit",
    fit_window: str = "full",
    horizon: int = HORIZON,
) -> np.ndarray:
    """1 - prod_k (1 - h(t+k)) with the features frozen at hour t; only ICU time moves on.

    eta_x: the feature part of the linear predictor. alpha: baseline per ICU-time group.
    """
    survival = np.ones(len(hour))
    for k in range(1, horizon + 1):
        survival *= 1 - hazard(alpha[time_group(hour + k, fit_window)] + eta_x, link)
    return 1 - survival


def leaky_risk(h: np.ndarray, patient: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """The same product with hazards computed from the REAL future rows. Wrong on purpose.

    Rows must be sorted by patient and hour. When the record ends inside the window, the last
    available hazard is repeated, so the length of the record is not leaked as well.
    """
    n = len(h)
    is_last = np.r_[patient[1:] != patient[:-1], True]
    # index of the last row of each row's patient
    last = np.flatnonzero(is_last)[np.r_[0, np.cumsum(is_last)[:-1]]]
    survival = np.ones(n)
    for k in range(1, horizon + 1):
        survival *= 1 - h[np.minimum(np.arange(n) + k, last)]
    return 1 - survival
