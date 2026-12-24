"""Discrete-time hazard model: likelihood, gradient, information and Newton-Raphson.

For every patient-hour in the risk set, y = 1 if the event happens in that hour. With
eta = alpha_group(t) + beta'x and h = P(T = t | T >= t, x):

    logit link      h = 1 / (1 + exp(-eta))
    cloglog link    h = 1 - exp(-exp(eta))      (grouped proportional hazards)

    loglik = sum over the risk set of  y log h + (1 - y) log(1 - h)

This is the likelihood of a binary regression on the risk-set table, so the only
survival-specific part is which rows go in (targets.py).
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, log_expit

_CHUNK = 100_000
_ETA_MAX = 30.0


def hazard(eta: np.ndarray, link: str = "logit") -> np.ndarray:
    if link == "logit":
        return expit(eta)
    if link == "cloglog":
        return -np.expm1(-np.exp(np.minimum(eta, _ETA_MAX)))
    raise ValueError(f"unknown link {link!r}")


def log_likelihood(eta: np.ndarray, y: np.ndarray, link: str = "logit") -> float:
    if link == "logit":
        return float(np.sum(y * log_expit(eta) + (1 - y) * log_expit(-eta)))
    rate = np.exp(np.minimum(eta, _ETA_MAX))  # log(1 - h) = -rate
    return float(np.sum(np.where(y == 1, np.log(-np.expm1(-rate)), -rate)))


def score_and_weight(
    eta: np.ndarray, y: np.ndarray, link: str = "logit"
) -> tuple[np.ndarray, np.ndarray]:
    """d loglik / d eta, and the expected information per row."""
    h = hazard(eta, link)
    if link == "logit":
        return y - h, h * (1 - h)
    rate = np.exp(np.minimum(eta, _ETA_MAX))
    slope = rate * (1 - h)  # dh / d eta
    h = np.clip(h, 1e-300, 1.0)
    # (y - h) / (h (1 - h)) * slope, written so that it stays finite when h -> 1
    return np.where(y == 1, slope / h, -rate), rate * slope / h


def observed_weight(eta: np.ndarray, y: np.ndarray, link: str = "logit") -> np.ndarray:
    """- d^2 loglik / d eta^2 per row. Equals the expected information for the logit link."""
    s, w = score_and_weight(eta, y, link)
    if link == "logit":
        return w
    rate = np.exp(np.minimum(eta, _ETA_MAX))
    return np.where(y == 1, s * (rate + s - 1), rate)


@dataclass
class HazardFit:
    names: list[str]
    coef: np.ndarray
    cov: np.ndarray
    cov_cluster: np.ndarray | None
    link: str
    loglik: float
    n_rows: int
    n_events: int
    iterations: int
    ridge: float

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def se_cluster(self) -> np.ndarray | None:
        return None if self.cov_cluster is None else np.sqrt(np.diag(self.cov_cluster))

    def eta(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef

    def predict(self, X: np.ndarray) -> np.ndarray:
        return hazard(self.eta(X), self.link)


def _information(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = np.zeros((X.shape[1], X.shape[1]))
    for i in range(0, len(X), _CHUNK):
        block = X[i : i + _CHUNK]
        out += block.T @ (block * w[i : i + _CHUNK, None])
    return out


def _start(X: np.ndarray, y: np.ndarray, n_baseline: int, link: str) -> np.ndarray:
    """Baselines at the observed event rate of each group, all other coefficients at 0."""
    beta = np.zeros(X.shape[1])
    for g in range(n_baseline):
        rows = X[:, g] == 1
        rate = (y[rows].sum() + 0.5) / (rows.sum() + 1)
        beta[g] = np.log(-np.log1p(-rate)) if link == "cloglog" else np.log(rate / (1 - rate))
    return beta


def fit_hazard(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    *,
    link: str = "logit",
    clusters: np.ndarray | None = None,
    ridge: float = 0.0,
    n_baseline: int = 0,
    tol: float = 1e-9,
    max_iter: int = 50,
) -> HazardFit:
    """Maximum likelihood by Newton-Raphson (Fisher scoring for cloglog).

    X holds the baseline-group indicators in its first `n_baseline` columns and no intercept.
    `ridge` adds -ridge/2 * beta^2 for the other columns: a N(0, 1/ridge) prior.
    `clusters` (patient ids) adds patient-clustered standard errors.
    """
    y = np.asarray(y, dtype=float)
    k = X.shape[1]
    penalty = np.full(k, float(ridge))
    penalty[:n_baseline] = 0.0
    beta = _start(X, y, n_baseline, link)

    def objective(b):
        return log_likelihood(X @ b, y, link) - 0.5 * float(penalty @ b**2)

    current = objective(beta)
    for iteration in range(1, max_iter + 1):  # noqa: B007 - reported in the result
        s, w = score_and_weight(X @ beta, y, link)
        gradient = X.T @ s - penalty * beta
        step = np.linalg.solve(_information(X, w) + np.diag(penalty), gradient)
        size = 1.0
        while (new := objective(beta + size * step)) < current - 1e-9 and size > 1e-6:
            size /= 2  # step halving keeps the likelihood increasing
        beta = beta + size * step
        current = new
        if gradient @ step < tol:
            break
    else:
        raise RuntimeError(f"no convergence after {max_iter} iterations")

    s, w = score_and_weight(X @ beta, y, link)
    cov = np.linalg.inv(_information(X, w) + np.diag(penalty))
    cov_cluster = None
    if clusters is not None:
        # sandwich estimator: observed information outside, summed patient scores inside
        bread = np.linalg.inv(
            _information(X, observed_weight(X @ beta, y, link)) + np.diag(penalty)
        )
        _, index = np.unique(clusters, return_inverse=True)
        n_clusters = index.max() + 1
        sums = np.column_stack(
            [np.bincount(index, weights=X[:, j] * s, minlength=n_clusters) for j in range(k)]
        )
        n = len(y)
        correction = n_clusters / (n_clusters - 1) * (n - 1) / (n - k)
        cov_cluster = correction * bread @ (sums.T @ sums) @ bread
    return HazardFit(
        names=list(names), coef=beta, cov=cov, cov_cluster=cov_cluster, link=link,
        loglik=log_likelihood(X @ beta, y, link), n_rows=len(y), n_events=int(y.sum()),
        iterations=iteration, ridge=ridge,
    )  # fmt: skip
