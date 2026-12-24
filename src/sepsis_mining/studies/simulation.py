"""Rehearsal on synthetic data (docs/mining/PLAN.md, tasks M2 and M3)."""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import polars as pl

from sepsis_mining.config import TABLES, load_config
from sepsis_mining.evaluate import auroc, average_precision, calibration
from sepsis_mining.models import LinearModel, fit_linear
from sepsis_mining.runs import start_run
from sepsis_mining.simulate import (
    NULL_FEATURE,
    SIM_FEATURES,
    SimParams,
    simulate_cohort,
    true_six_hour_risk,
)
from sepsis_mining.targets import GROUP_NAMES, eligible

Z = 1.959964
AGE0 = 62.0


def original_units(model: LinearModel) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and standard errors per original unit; baselines at X1 = X2 = 0, age 62."""
    g, names = model.n_baseline, model.prep.names
    params = [model.prep.params[n] for n in names]
    std = np.array([p["std"] for p in params])
    mean = np.array([p["mean"] for p in params])
    reference = np.array([AGE0 if n == "age" else 0.0 for n in names])
    A = np.zeros((g + len(names), g + len(names)))
    A[:g, :g] = np.eye(g)
    A[:g, g:] = (reference - mean) / std
    A[g:, g:] = np.diag(1 / std)
    return A @ model.fit.coef, np.sqrt(np.diag(A @ model.fit.cov @ A.T))


def _long(model: LinearModel, p: SimParams) -> list[dict]:
    coef, se = original_units(model)
    truth = dict(zip(GROUP_NAMES, p.alpha, strict=True))
    truth |= {"x1": p.b1, "x2": p.b2, "age": p.b_age, "null": 0.0}
    names = [*GROUP_NAMES[: model.n_baseline], *model.prep.names]
    return [
        {"term": n, "truth": float(truth[n]), "estimate": float(c), "se": float(s)}
        for n, c, s in zip(names, coef, se, strict=True)
    ]


def one_repetition(scenario: str, params: SimParams, seed: int) -> list[dict]:
    rng = np.random.default_rng([seed, sum(map(ord, scenario))])
    df = simulate_cohort(params, rng)
    fit = partial(fit_linear, target="hazard", features=SIM_FEATURES, clip=None, cluster=False)
    if scenario == "null_predictor":
        model = fit(df, features=(*SIM_FEATURES, NULL_FEATURE))
    elif scenario == "clipped":
        model = fit(df, clip=(0.01, 0.99))
    elif scenario in ("after_event_as_0", "after_event_as_1"):
        # the classic mistakes: rows after the event stay in, with the event indicator or the label
        mask = (~df["prevalent"] & (df["hour"] > df["first_hour"])).to_numpy()
        target = "y_hazard" if scenario == "after_event_as_0" else "sepsis_label"
        model = fit(df, mask=mask, y=df[target].to_numpy())
    elif scenario == "shifted_ahead":
        ahead = df.with_columns(
            pl.col("x_1", "x_2").shift(-1).over("patient_id").fill_null(pl.col("x_1", "x_2"))
        )
        model = fit(ahead)
    else:
        model = fit(df)
    rows = [{"scenario": scenario, "seed": seed, "events": model.fit.n_events, **r}
            for r in _long(model, params)]  # fmt: skip
    return rows


def _limit_threads() -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def repeat(scenario: str, params: SimParams, reps: int, workers: int) -> pl.DataFrame:
    with ProcessPoolExecutor(workers, initializer=_limit_threads) as pool:
        out = pool.map(partial(one_repetition, scenario, params), range(reps), chunksize=5)
        return pl.DataFrame([row for rows in out for row in rows])


def recovery_table(estimates: pl.DataFrame) -> pl.DataFrame:
    e, t, se = pl.col("estimate"), pl.col("truth"), pl.col("se")
    return (
        estimates.group_by("scenario", "term", maintain_order=True)
        .agg(
            repetitions=pl.len(),
            mean_events=pl.col("events").mean(),
            truth=t.first(),
            mean_estimate=e.mean(),
            bias=(e - t).mean(),
            mc_se=e.std() / pl.len().sqrt(),
            empirical_sd=e.std(),
            mean_se=se.mean(),
            coverage=((e - t).abs() <= Z * se).mean(),
            rejects_zero=((e / se).abs() > Z).mean(),
        )
        .with_columns(
            bias_pct=pl.when(pl.col("truth") != 0).then(100 * pl.col("bias") / pl.col("truth")),
            se_ratio=pl.col("mean_se") / pl.col("empirical_sd"),
        )
    )


def gate(recovery: pl.DataFrame) -> dict[str, bool]:
    """Acceptance limits fixed in the plan (M3)."""
    checks = {}
    main = recovery.filter(pl.col("scenario") == "correct")
    for r in main.filter(pl.col("term").is_in(["x1", "x2", "age"])).iter_rows(named=True):
        limit = max(0.05 * abs(r["truth"]), 2 * r["mc_se"])
        checks[f"{r['term']}: bias"] = abs(r["bias"]) < limit
        checks[f"{r['term']}: coverage 92-98%"] = 0.92 <= r["coverage"] <= 0.98
        checks[f"{r['term']}: SE within 10%"] = abs(r["se_ratio"] - 1) <= 0.10
    null = recovery.filter((pl.col("scenario") == "null_predictor") & (pl.col("term") == "null"))
    checks["no-effect predictor: 2-8% false positives"] = 0.02 <= null["rejects_zero"][0] <= 0.08
    return checks


def long_stay_mechanisms(n: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scenario 8: which selection of long non-septic stays reproduces the real pattern?"""
    rates, ends = [], []
    for kind in ("keep", "drop", "truncate"):
        # At a realistic event rate and with the discharge rate of the real data's bulk.
        params = SimParams(n=n, intercept=-7.0, long_stays=kind, baseline=(0.0,) * 6)
        df = simulate_cohort(params, np.random.default_rng(seed))
        risk = df.filter(pl.col("in_risk")).with_columns(
            group=pl.Series(np.searchsorted((6, 12, 24, 48, 59), pl.Series.to_numpy(
                df.filter(pl.col("in_risk"))["hour"])))
        )  # fmt: skip
        r = (
            risk.group_by("group")
            .agg(pl.len().alias("rows"), pl.col("y_hazard").sum())
            .sort("group")
        )
        rates.append(r.with_columns(
            mechanism=pl.lit(kind), icu_hours=pl.Series([GROUP_NAMES[g] for g in r["group"]]),
            events_per_1000=1000 * pl.col("y_hazard") / pl.col("rows")))  # fmt: skip
        last = df.filter(pl.col("T").is_null()).unique("patient_id")
        ends.append(last.group_by("last_hour").len("patients").with_columns(mechanism=pl.lit(kind)))
    return pl.concat(rates), pl.concat(ends).sort("mechanism", "last_hour")


def whole_pipeline(n: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scenario 9: train and evaluate both models on new simulated patients, against the truth."""
    params = SimParams(n=n)
    train = simulate_cohort(params, np.random.default_rng([seed, 1]))
    test = simulate_cohort(params, np.random.default_rng([seed, 2]))
    hazard_model = fit_linear(train, target="hazard", features=SIM_FEATURES, clip=None)
    window = fit_linear(train, target="window", features=SIM_FEATURES, clip=None)

    rows = test.filter(pl.Series(eligible(test, "window"))).sample(20_000, seed=seed)
    x1, x2, age, hour = (rows[c].to_numpy() for c in ("x_1", "x_2", "x_age", "hour"))
    truth = true_six_hour_risk(x1, x2, age, hour, params, np.random.default_rng([seed, 3]))
    risks = {
        "true 6-hour risk": truth,
        "logistic (window)": window.predict(rows),
        "hazard, frozen covariates": hazard_model.frozen(rows),
    }
    y = rows["y_window"].to_numpy()
    out = [
        {"risk": name, "auroc": auroc(y, p), "auprc": average_precision(y, p),
         "mean_abs_error_vs_truth": float(np.abs(p - truth).mean()),
         "correlation_with_truth": float(np.corrcoef(p, truth)[0, 1]), **calibration(y, p)}
        for name, p in risks.items()
    ]  # fmt: skip
    leak = []
    for shift in (0, 1, 3, 6):  # window model fed with predictors from the future
        moved = [
            d.with_columns(
                pl.col("x_1", "x_2").shift(-shift).over("patient_id").fill_null(
                    pl.col("x_1", "x_2").last().over("patient_id")
                )
            )
            for d in (train, test)
        ]  # fmt: skip
        model = fit_linear(moved[0], target="window", features=SIM_FEATURES, clip=None)
        e = moved[1].filter(pl.Series(eligible(moved[1], "window")))
        leak.append({"hours_ahead": shift,
                     "auroc": auroc(e["y_window"].to_numpy(), model.predict(e))})  # fmt: skip
    return pl.DataFrame(out), pl.DataFrame(leak)


def run(config: str = "simulation", **override) -> dict[str, bool]:
    cfg = load_config(config) | override
    base = SimParams(n=cfg["patients"])
    scenarios = {
        "correct": base,
        "null_predictor": base,
        "real_event_rate": base.with_(intercept=-7.0),
        "clipped": base,
        "after_event_as_0": base,
        "after_event_as_1": base,
        "shifted_ahead": base,
        "sparse_measurements": base.with_(observe_prob=0.15),
        "hidden_differences": base.with_(frailty_sd=1.0),
    }
    workers = min(cfg["workers"], os.cpu_count() or 1)
    with start_run("simulation", cfg, seed=cfg["seed"], data_version="simulated") as r:
        frames = []
        for name, params in scenarios.items():
            reps = (
                cfg["gate_repetitions"]
                if name in ("correct", "null_predictor")
                else cfg["repetitions"]
            )
            frames.append(repeat(name, params, reps, workers))
        estimates = pl.concat(frames)
        estimates.write_parquet(r.artifact(r.out_dir / "estimates.parquet"))
        recovery = recovery_table(estimates)
        rates, ends = long_stay_mechanisms(cfg["mechanism_patients"], cfg["seed"])
        pipeline, leak = whole_pipeline(cfg["pipeline_patients"], cfg["seed"])
        TABLES.mkdir(parents=True, exist_ok=True)
        for name, table in {
            "simulation_recovery": recovery, "simulation_long_stays": rates,
            "simulation_record_ends": ends, "simulation_pipeline": pipeline,
            "simulation_future_shift": leak,
        }.items():  # fmt: skip
            table.write_csv(r.artifact(TABLES / f"{name}.csv"), float_precision=5)
        checks = gate(recovery)
        r.metrics |= {"gate": checks, "gate_passed": all(checks.values())}
    return checks
