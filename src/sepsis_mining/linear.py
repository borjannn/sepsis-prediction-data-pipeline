"""Interpretable models: discrete-time hazard and dynamic logistic regression.

Maximum likelihood by Newton/Fisher scoring in chunks, with a logit or complementary log-log
link. The hazard model's person-period likelihood factorises over hours, so model-based standard
errors apply; the future-window target overlaps between hours, so it needs patient-clustered ones.
"""

from dataclasses import dataclass, field

import numpy as np

# ICU-time baseline alpha_t: reference group is 13-24 h.
TIME_GROUPS = {
    "icu_1_6h": (0, 6),
    "icu_7_12h": (6, 12),
    "icu_25_48h": (24, 48),
    "icu_49h_plus": (48, 1e9),
}

# For models trained on the first 48 recorded hours: too few rows for a separate last group.
EARLY_TIME_GROUPS = {"icu_1_6h": (0, 6), "icu_7_12h": (6, 12), "icu_25h_plus": (24, 1e9)}

# A small, clinically motivated set: few enough coefficients to read and defend.
CORE = [
    "age",
    "gender",
    "hr_last",
    "temp_last",
    "resp_last",
    "o2sat_last",
    "map_or_derived",
    "pulse_pressure",
    "shock_index",
    "hr_mean_24h",
    "temp_max_24h",
    "resp_mean_24h",
    "map_min_24h",
    "hr_slope_24h",
    "resp_slope_24h",
    "wbc_last",
    "lactate_last",
    "creatinine_last",
    "bun_last",
    "bilirubin_total_last",
    "platelets_last",
    "glucose_last",
    "ph_last",
    "paco2_last",
    "hco3_last",
    "fio2_last",
    "hct_last",
    "sirs_temp",
    "sirs_wbc",
]
LOG = {
    "lactate_last",
    "creatinine_last",
    "bun_last",
    "bilirubin_total_last",
    "platelets_last",
    "glucose_last",
    "wbc_last",
}


@dataclass
class Design:
    """Train-fitted preprocessing: log, clip to 1st/99th percentile, median-impute, standardise."""

    names: list[str]
    process: list[str] = field(default_factory=list)
    stats: np.ndarray | None = None
    groups: dict = field(default_factory=lambda: TIME_GROUPS)

    def _values(self, X, cols):
        names = [*self.names, *self.process]
        out = np.empty((len(X), len(names)), np.float64)
        for j, n in enumerate(names):
            v = X[:, cols[f"feat_{n}"]].astype(np.float64)
            out[:, j] = np.log1p(np.maximum(v, 0)) if n in LOG or n in self.process else v
        return out

    def fit(self, X, cols):
        v = self._values(X, cols)
        lo, med, hi = np.nanpercentile(v, [1, 50, 99], axis=0)
        filled = np.where(np.isnan(v), med, np.clip(v, lo, hi))
        sd = filled.std(0)
        self.stats = np.stack([lo, med, hi, filled.mean(0), np.where(sd > 0, sd, 1)])
        return self

    def __call__(self, X, cols):
        lo, med, hi, mean, sd = self.stats
        v = self._values(X, cols)
        v = (np.where(np.isnan(v), med, np.clip(v, lo, hi)) - mean) / sd
        t = X[:, cols["feat_iculos"]]
        base = [np.ones(len(X))] + [(t > a) & (t <= b) for a, b in self.groups.values()]
        return np.column_stack([*base, v])

    @property
    def terms(self):
        return ["intercept", *self.groups, *self.names, *self.process]


def inverse_link(eta, link):
    if link == "logit":
        return 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
    return -np.expm1(-np.exp(np.clip(eta, -30, 3)))


def fit_glm(D, y, link="logit", ridge=1.0, cluster=None, max_iter=50, chunk=100_000):
    """Returns (coefficients, standard errors). ridge is a tiny stabiliser, intercept excluded."""
    k = D.shape[1]
    beta = np.zeros(k)
    rate = y.mean()
    beta[0] = np.log(rate / (1 - rate)) if link == "logit" else np.log(-np.log1p(-rate))
    penalty = np.full(k, float(ridge))
    penalty[0] = 0

    def score_info(b):
        info, score, per_row = np.zeros((k, k)), np.zeros(k), []
        for i in range(0, len(y), chunk):
            d, t = D[i : i + chunk], y[i : i + chunk]
            eta = d @ b
            mu = np.clip(inverse_link(eta, link), 1e-12, 1 - 1e-12)
            if link == "logit":
                w, r = mu * (1 - mu), t - mu
            else:
                dmu = np.exp(np.clip(eta, -30, 3)) * (1 - mu)
                w, r = dmu**2 / (mu * (1 - mu)), (t - mu) * dmu / (mu * (1 - mu))
            info += (d * w[:, None]).T @ d
            score += d.T @ r
            per_row.append(r)
        return info, score, np.concatenate(per_row)

    for _ in range(max_iter):
        info, score, _r = score_info(beta)
        step = np.linalg.solve(info + np.diag(penalty), score - penalty * beta)
        beta = beta + step
        if np.abs(step).max() < 1e-7:
            break
    else:
        raise RuntimeError("GLM did not converge")
    info, _s, r = score_info(beta)
    cov = np.linalg.inv(info + np.diag(penalty))
    if cluster is not None:
        m = int(cluster.max()) + 1
        g = np.column_stack([np.bincount(cluster, D[:, j] * r, m) for j in range(k)])
        cov = cov @ (g.T @ g) @ cov
    return beta, np.sqrt(np.diag(cov))
