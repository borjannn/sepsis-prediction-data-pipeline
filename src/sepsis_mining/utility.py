"""Challenge utility: official script and a fast equivalent (D28).

The fast version uses the utility of predicting 1 or 0 at every single hour (`u_pos`, `u_neg`),
so a score is a sum. The official script in third_party/ is the reference (see the tests).
"""

import importlib.util
from functools import lru_cache

import numpy as np

from sepsis_mining.config import ROOT


@lru_cache
def official():
    path = ROOT / "third_party" / "evaluation-2019" / "evaluate_sepsis_score.py"
    spec = importlib.util.spec_from_file_location("evaluate_sepsis_score", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official_utility(labels: list[np.ndarray], predictions: list[np.ndarray]) -> float:
    """Normalised utility with the organisers' own per-patient function (one array per patient)."""
    f = official().compute_prediction_utility
    observed = best = inaction = 0.0
    for y, p in zip(labels, predictions, strict=True):
        optimal = np.zeros(len(y))
        if y.any():
            t_sepsis = np.argmax(y) + 6
            optimal[max(0, t_sepsis - 12) : min(t_sepsis + 3 + 1, len(y))] = 1
        observed += f(y, p)
        best += f(y, optimal)
        inaction += f(y, np.zeros(len(y)))
    return float((observed - inaction) / (best - inaction))


def hourly_utility(row: np.ndarray, t_sepsis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(u_pos, u_neg) per row. row: 0-based row index; t_sepsis: first positive row + 6, or NaN."""
    d = row - t_sepsis
    septic = ~np.isnan(t_sepsis)
    with np.errstate(invalid="ignore"):
        pos = np.where(d <= -6, np.maximum(d / 6 + 2, -0.05), np.where(d <= 3, -d / 9 + 1 / 3, 0.0))
        neg = np.where(d <= -6, 0.0, np.where(d <= 3, -2 * d / 9 - 4 / 3, 0.0))
    return np.where(septic, pos, -0.05), np.where(septic, neg, 0.0)


def normaliser(u_pos: np.ndarray, u_neg: np.ndarray) -> tuple[float, float]:
    """(inaction total, best total - inaction total)."""
    inaction = float(u_neg.sum())
    return inaction, float(np.maximum(u_pos, u_neg).sum()) - inaction


def utility(alarm: np.ndarray, u_pos: np.ndarray, u_neg: np.ndarray) -> float:
    _, span = normaliser(u_pos, u_neg)
    return float((alarm * (u_pos - u_neg)).sum()) / span


def best_threshold(score: np.ndarray, u_pos: np.ndarray, u_neg: np.ndarray) -> tuple[float, float]:
    """Threshold (alarm if score >= threshold) with the highest utility, and that utility."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    gain = np.cumsum((u_pos - u_neg)[order])
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    candidates = np.flatnonzero(last_of_tie)
    best = candidates[np.argmax(gain[candidates])]
    _, span = normaliser(u_pos, u_neg)
    if gain[best] <= 0:  # never alarming is better than any threshold
        return float("inf"), 0.0
    return float(s[best]), float(gain[best]) / span
