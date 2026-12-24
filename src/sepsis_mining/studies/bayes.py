"""Bayesian discrete-time hazard model on a small sample (docs/mining/PLAN.md, task A5)."""

import os

import numpy as np
import polars as pl
from scipy.special import expit, logit

from sepsis_mining import plots
from sepsis_mining.alarms import alarm_timing, policy_score, threshold_at_burden
from sepsis_mining.config import load_config
from sepsis_mining.data import load_table
from sepsis_mining.evaluate import Bootstrap, auroc, interval
from sepsis_mining.features import VALUES
from sepsis_mining.models import design, fit_linear
from sepsis_mining.risk import frozen_risk
from sepsis_mining.runs import start_run
from sepsis_mining.studies.common import save_table
from sepsis_mining.targets import GROUP_NAMES, eligible

LAST_HOUR = 42  # last hour with a complete 6-hour window inside the first 48 hours
BASELINE_SD = 2.0


def sample_patients(train: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    ids = train["patient_id"].unique().sort().to_numpy()
    chosen = np.random.default_rng(seed).choice(ids, n, replace=False)
    return train.filter(pl.col("patient_id").is_in(chosen.tolist()))


def fit_posterior(X: np.ndarray, y: np.ndarray, g: int, scale: float, cfg: dict):
    """N(0, scale) prior on standardised coefficients; vague prior around the event rate."""
    import nutpie
    import pymc as pm

    with pm.Model() as model:
        alpha = pm.Normal("alpha", logit(y.mean()), BASELINE_SD, shape=g)
        beta = pm.Normal("beta", 0.0, scale, shape=X.shape[1] - g)
        eta = alpha[X[:, :g].argmax(1)] + pm.math.dot(X[:, g:], beta)
        # y is 0 almost everywhere: log-likelihood = sum over events of eta - sum log(1 + e^eta)
        events = np.flatnonzero(y == 1)
        pm.Potential("likelihood", eta[events].sum() - pm.math.log1pexp(eta).sum())
    return nutpie.sample(
        nutpie.compile_pymc_model(model), draws=cfg["draws"], tune=cfg["tune"],
        chains=cfg["chains"], cores=min(cfg["chains"], os.cpu_count() or 1), seed=cfg["seed"],
        progress_bar=False,
    )  # fmt: skip


def draws_matrix(posterior) -> np.ndarray:
    """Draws x coefficients, baselines first."""
    a, b = (posterior[v].values for v in ("alpha", "beta"))
    return np.concatenate([a, b], axis=-1).reshape(-1, a.shape[-1] + b.shape[-1])


def prior_predictive(X: np.ndarray, g: int, rate: float, scale: float, seed: int) -> dict:
    """What the priors alone say about the share of patient-hours with an event."""
    rng = np.random.default_rng(seed)
    rows = X[rng.choice(len(X), 5000, replace=False)]
    baseline = rng.normal(logit(rate), BASELINE_SD, (500, g))
    theta = np.hstack([baseline, rng.normal(0, scale, (500, X.shape[1] - g))])
    mean_rate = expit(rows @ theta.T).mean(0)
    low, mid, high = np.quantile(mean_rate, [0.025, 0.5, 0.975])
    return {"prior_scale": scale, "rate_low": low, "rate_median": mid, "rate_high": high}


def posterior_predictive(theta, X, y, hour, seed: int) -> pl.DataFrame:
    """Observed event counts against counts simulated from the posterior, by ICU-time group."""
    rng = np.random.default_rng(seed)
    group = X[:, : len(GROUP_NAMES[:4])].argmax(1)
    draws = theta[rng.choice(len(theta), 300, replace=False)]
    simulated = np.empty((len(draws), 4))
    for i, t in enumerate(draws):
        events = rng.random(len(X)) < expit(X @ t)
        simulated[i] = np.bincount(group, weights=events, minlength=4)
    observed = np.bincount(group, weights=y, minlength=4)
    rows = []
    for k in range(4):
        low, high = np.quantile(simulated[:, k], [0.025, 0.975])
        row = {"icu_hours": GROUP_NAMES[k], "observed": observed[k], "low": low, "high": high}
        rows.append(row | {"predicted_mean": simulated[:, k].mean()})
    total = simulated.sum(1)
    low, high = np.quantile(total, [0.025, 0.975])
    rows.append({"icu_hours": "all", "observed": observed.sum(), "predicted_mean": total.mean(),
                 "low": low, "high": high})  # fmt: skip
    return pl.DataFrame(rows)


def draw_risks(model, theta: np.ndarray, rows: pl.DataFrame) -> np.ndarray:
    """Frozen 6-hour risk for every row and draw (rows x draws, 32 bit)."""
    Z, hour, g = model.prep.transform(rows), rows["hour"].to_numpy(), model.n_baseline
    out = np.empty((rows.height, len(theta)), np.float32)
    for j, t in enumerate(theta):
        out[:, j] = frozen_risk(Z @ t[g:], t[:g], hour, fit_window="first48")
    return out


def uncertainty_alarms(rows, risks, mle, cfg) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Three ways to turn the same posterior into an alarm, compared at equal alarm burden.

    'More than 80% of draws exceed the threshold' equals a threshold on the 20th percentile.
    """
    scores = {
        "Posterior mean": risks.mean(1).astype(float),
        "20th percentile of the draws": np.quantile(risks, 0.2, axis=1).astype(float),
        "Maximum likelihood": mle,
    }
    patient, septic = rows["patient_id"].to_numpy(), rows["T"].is_not_null().to_numpy()
    mask = rows["in_window"].to_numpy()
    y, hour = rows["y_window"].to_numpy()[mask], rows["hour"].to_numpy()[mask]
    boot = Bootstrap.create(patient, 1000, cfg["seed"])
    ranking, alarms = [], []
    for name, s in scores.items():
        low, high = interval(boot.auroc(y, s[mask], patient[mask]))
        ranking.append({"score": name, "auroc": auroc(y, s[mask]), "low": low, "high": high,
                        "auroc_same_hour": auroc(y, s[mask], hour)})  # fmt: skip
        latched = policy_score(s, patient, "latched")
        for burden in cfg["burdens"]:
            threshold = threshold_at_burden(latched, patient, septic, burden)
            timing = alarm_timing(rows, latched >= threshold)
            alarms.append({"score": name, "burden": burden, "threshold": threshold, **timing})
    return pl.DataFrame(ranking), pl.DataFrame(alarms)


def run(config: str = "bayes") -> None:
    import arviz as az

    cfg = load_config(config)
    df, version = load_table()
    spec = tuple(f for f in VALUES if f.name in cfg["features"])
    train = sample_patients(df.filter(pl.col("split") == "train"), cfg["patients"], cfg["seed"])
    mle = fit_linear(train, target="hazard", features=spec, fit_window="first48")
    rows = train.filter(pl.Series(eligible(train, "hazard", "first48")))
    X, names, g = design(rows, mle.prep, "first48")
    y = rows["y_hazard"].to_numpy().astype(float)
    with start_run("bayes", cfg, data_version=version, seed=cfg["seed"]) as r:
        prior = [prior_predictive(X, g, y.mean(), s, cfg["seed"]) for s in cfg["prior_scales"]]
        save_table(r, pl.DataFrame(prior), "bayes_prior_predictive")
        summaries, main = [], None
        for scale in cfg["prior_scales"]:
            trace = fit_posterior(X, y, g, scale, cfg)
            theta = draws_matrix(trace.posterior)
            chains = np.concatenate([trace.posterior[v].values for v in ("alpha", "beta")], axis=-1)
            path = r.artifact(r.out_dir / f"draws_prior_{scale}.npz")
            np.savez(path, chains=chains, names=names)
            divergent = int(trace.sample_stats["diverging"].values.sum())
            for j, name in enumerate(names):
                c, low, high = chains[:, :, j], *np.quantile(theta[:, j], [0.025, 0.975])
                summaries.append({
                    "prior_scale": scale, "term": name, "posterior_mean": theta[:, j].mean(),
                    "posterior_sd": theta[:, j].std(), "low": low, "high": high,
                    "rhat": float(az.rhat(c)), "ess_bulk": float(az.ess(c)),
                    "ess_tail": float(az.ess(c, method="tail", prob=(0.05, 0.95))),
                    "divergences": divergent,
                    "mle": mle.fit.coef[j], "mle_se": mle.fit.se[j],
                })  # fmt: skip
            if main is None:
                main = (chains, theta)
        summary = save_table(r, pl.DataFrame(summaries), "bayes_coefficients")
        chains, theta = main
        hour = rows["hour"].to_numpy()
        check = posterior_predictive(theta, X, y, hour, cfg["seed"])
        save_table(r, check, "bayes_posterior_predictive")

        val = df.filter((pl.col("split") == "validation") & (pl.col("hour") <= LAST_HOUR))
        thin = theta[np.linspace(0, len(theta) - 1, cfg["score_draws"]).astype(int)]
        risks = draw_risks(mle, thin, val)
        ranking, alarms = uncertainty_alarms(val, risks, mle.frozen(val), cfg)
        save_table(r, ranking, "bayes_ranking")
        save_table(r, alarms, "bayes_alarms")
        width = np.quantile(risks, 0.975, axis=1) / np.quantile(risks, 0.025, axis=1)
        r.metrics |= {
            "events": int(y.sum()), "rows": len(y),
            "max_rhat": summary["rhat"].max(), "min_ess": summary["ess_bulk"].min(),
            "divergences": summary["divergences"].max(),
            "median_ratio_of_97.5_to_2.5_percentile_risk": float(np.median(width)),
        }  # fmt: skip
        fit = pl.DataFrame(
            {"quantity": list(r.metrics), "value": [float(v) for v in r.metrics.values()]}
        )
        save_table(r, fit, "bayes_fit")
        plots.save(figure_posterior(summary, names, g), "bayes_coefficients")
        plots.save(figure_trace(chains, names), "bayes_trace")


def _labels(names: list[str]) -> list[str]:
    label = {f.name: f.label for f in VALUES}
    return [label.get(n, n) for n in names]


def figure_posterior(summary: pl.DataFrame, names: list[str], g: int):
    fig, ax = plots.grid(1, 1, width=6.6, height=3.6)
    order = names[g:][::-1]
    styles = {0.5: plots.AQUA, 1.0: plots.BLUE, 2.5: plots.ORANGE}
    for i, (scale, color) in enumerate(styles.items()):
        d = summary.filter(pl.col("prior_scale") == scale, pl.col("term").is_in(order))
        y = np.array([order.index(t) for t in d["term"]]) + 0.27 - 0.18 * i
        plots.dots(ax, y, d["posterior_mean"], d["low"], d["high"], color, f"Prior N(0, {scale:g})")
    d = summary.filter(pl.col("prior_scale") == 1.0, pl.col("term").is_in(order))
    y = np.array([order.index(t) for t in d["term"]]) + 0.27 - 0.18 * 3
    plots.dots(ax, y, d["mle"], d["mle"] - 1.96 * d["mle_se"], d["mle"] + 1.96 * d["mle_se"],
               plots.MUTED, "Maximum likelihood", marker="s")  # fmt: skip
    ax.axvline(0, color=plots.MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.set_yticks(range(len(order)), _labels(order))
    ax.set(
        title="Posterior and maximum likelihood agree", xlabel="Coefficient per standard deviation"
    )
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return fig


def figure_trace(chains: np.ndarray, names: list[str]):
    colors = (plots.BLUE, plots.ORANGE, plots.AQUA, plots.YELLOW)
    fig, axes = plots.grid(3, 4, width=11, height=1.6, sharex=True)
    for j, (ax, name) in enumerate(zip(axes.flat, _labels(names), strict=True)):
        for c, color in zip(chains[:, :, j], colors, strict=False):
            ax.plot(c, color=color, lw=0.4, alpha=0.8)
        ax.set_title(name, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Draw")
    return fig
