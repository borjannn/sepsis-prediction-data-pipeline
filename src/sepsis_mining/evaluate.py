"""Metrics for early-warning models, with patient-level bootstrap (D26-D31)."""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from sepsis_mining.hazard import fit_hazard
from sepsis_mining.utility import normaliser


@njit(cache=True)
def _auc_pairs(y, s, block, w):
    """Weighted concordant pairs and all pairs, comparing only rows of the same block.

    Rows are sorted by (block, score). Ties count one half.
    """
    concordant = pairs = 0.0
    n, i = len(y), 0
    while i < n:
        b = block[i]
        negatives = positives = below = 0.0
        while i < n and block[i] == b:
            tie, tie_pos, tie_neg = s[i], 0.0, 0.0
            while i < n and block[i] == b and s[i] == tie:
                if y[i]:
                    tie_pos += w[i]
                else:
                    tie_neg += w[i]
                i += 1
            below += tie_pos * (negatives + 0.5 * tie_neg)
            negatives += tie_neg
            positives += tie_pos
        concordant += below
        pairs += positives * negatives
    return concordant, pairs


@njit(cache=True)
def _average_precision(y, s, w):
    """Weighted average precision; rows sorted by ascending score, read from the top."""
    total = 0.0
    for i in range(len(y)):
        total += w[i] * y[i]
    if total == 0:
        return np.nan
    tp = fp = ap = 0.0
    i = len(y) - 1
    while i >= 0:
        tie, gained = s[i], 0.0
        while i >= 0 and s[i] == tie:
            if y[i]:
                tp += w[i]
                gained += w[i]
            else:
                fp += w[i]
            i -= 1
        if gained > 0:
            ap += gained / total * tp / (tp + fp)
    return ap


@njit(cache=True, parallel=True)
def _boot_auc(y, s, block, patient, counts):
    out = np.empty(counts.shape[0])
    for r in prange(counts.shape[0]):
        w = np.empty(len(y))
        for i in range(len(y)):
            w[i] = counts[r, patient[i]]
        c, p = _auc_pairs(y, s, block, w)
        out[r] = c / p if p > 0 else np.nan
    return out


@njit(cache=True, parallel=True)
def _boot_ap(y, s, patient, counts):
    out = np.empty(counts.shape[0])
    for r in prange(counts.shape[0]):
        w = np.empty(len(y))
        for i in range(len(y)):
            w[i] = counts[r, patient[i]]
        out[r] = _average_precision(y, s, w)
    return out


def auroc(y: np.ndarray, score: np.ndarray, block: np.ndarray | None = None) -> float:
    """AUROC; with `block` (for example the ICU hour) only pairs within a block are compared."""
    block = np.zeros(len(y), np.int64) if block is None else np.asarray(block, np.int64)
    order = np.lexsort((score, block))
    c, p = _auc_pairs(
        np.asarray(y, np.int64)[order], np.asarray(score, float)[order], block[order],
        np.ones(len(y)),
    )  # fmt: skip
    return c / p if p > 0 else float("nan")


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    y = np.asarray(y, np.int64)[order]
    return _average_precision(y, np.asarray(score, float)[order], np.ones(len(y)))


def calibration(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Brier score, scaled Brier score, observed/expected ratio, calibration intercept and slope."""
    y = np.asarray(y, float)
    rate = y.mean()
    brier = float(np.mean((p - y) ** 2))
    lp = np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
    ones = np.ones(len(y))
    fit = fit_hazard(np.column_stack([ones, lp]), y, ["a", "b"], n_baseline=1)
    # calibration-in-the-large: Newton steps for an intercept with the slope fixed at 1
    shift = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(lp + shift)))
        step = (y - q).sum() / (q * (1 - q)).sum()
        shift += step
        if abs(step) < 1e-10:
            break
    return {
        "event_rate": float(rate),
        "mean_risk": float(np.mean(p)),
        "observed_expected": float(rate / np.mean(p)),
        "brier": brier,
        "brier_scaled": 1 - brier / float(rate * (1 - rate)),
        "calibration_intercept": float(shift),
        "calibration_slope": float(fit.coef[1]),
    }


def calibration_curve(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Observed rate and mean risk in groups of equal size, with Wilson 95% intervals."""
    out = []
    for rows in np.array_split(np.argsort(p, kind="stable"), bins):
        n, k = len(rows), float(np.sum(y[rows]))
        z, rate = 1.959964, k / n
        centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        out.append({"mean_risk": float(p[rows].mean()), "observed": rate,
                    "low": centre - half, "high": centre + half, "rows": n})  # fmt: skip
    return out


@dataclass
class Bootstrap:
    """Patient resamples shared by all models, so differences between models are paired."""

    patients: np.ndarray  # sorted unique ids
    counts: np.ndarray  # resamples x patients

    @classmethod
    def create(cls, patient: np.ndarray, reps: int = 1000, seed: int = 0) -> "Bootstrap":
        ids = np.unique(patient)
        rng = np.random.default_rng(seed)
        counts = np.empty((reps, len(ids)), np.int16)
        for r in range(reps):
            counts[r] = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        return cls(ids, counts)

    def index(self, patient: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.patients, patient)

    def auroc(self, y, score, patient, block=None) -> np.ndarray:
        block = np.zeros(len(y), np.int64) if block is None else np.asarray(block, np.int64)
        order = np.lexsort((score, block))
        return _boot_auc(
            np.asarray(y, np.int64)[order], np.asarray(score, float)[order], block[order],
            self.index(patient)[order], self.counts,
        )  # fmt: skip

    def average_precision(self, y, score, patient) -> np.ndarray:
        order = np.argsort(score, kind="stable")
        return _boot_ap(
            np.asarray(y, np.int64)[order], np.asarray(score, float)[order],
            self.index(patient)[order], self.counts,
        )  # fmt: skip

    def ratio(self, numerator, denominator, patient) -> np.ndarray:
        """Resampled sum(numerator) / sum(denominator) of row-level values."""
        index, n = self.index(patient), len(self.patients)
        a = self.counts @ np.bincount(index, weights=numerator, minlength=n)
        b = self.counts @ np.bincount(index, weights=denominator, minlength=n)
        return a / b

    def utility(self, alarm, u_pos, u_neg, patient) -> np.ndarray:
        return self.ratio(alarm * (u_pos - u_neg), np.maximum(u_pos, u_neg) - u_neg, patient)


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def utility_by_period(alarm, u_pos, u_neg, hour) -> dict[str, float]:
    """Contribution of each period to the total normalised utility; the parts add up to it."""
    _, span = normaliser(u_pos, u_neg)
    gain = alarm * (u_pos - u_neg) / span
    return {
        "utility_to_48h": float(gain[hour <= 48].sum()),
        "utility_49_59h": float(gain[(hour > 48) & (hour < 60)].sum()),
        "utility_from_60h": float(gain[hour >= 60].sum()),
    }
