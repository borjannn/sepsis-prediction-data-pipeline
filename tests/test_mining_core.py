"""Targets, features, preprocessing, hazard model and risks (docs/mining/PLAN.md, B4, B5, A1)."""

import numpy as np
import polars as pl
import pytest
from scipy.optimize import approx_fprime

pytest.importorskip("statsmodels")
import statsmodels.api as sm  # noqa: E402

from sepsis_mining.features import FEATURE_SETS, raw_features  # noqa: E402
from sepsis_mining.hazard import fit_hazard, hazard, log_likelihood, score_and_weight  # noqa: E402
from sepsis_mining.models import fit_linear  # noqa: E402
from sepsis_mining.preprocess import Preprocessor  # noqa: E402
from sepsis_mining.risk import frozen_risk, leaky_risk  # noqa: E402
from sepsis_mining.simulate import SIM_FEATURES, SimParams, simulate_cohort  # noqa: E402
from sepsis_mining.targets import add_targets, eligible, time_group  # noqa: E402


def patient(pid: str, first: int, last: int, event: int | None) -> pl.DataFrame:
    hours = range(first, last + 1)
    return pl.DataFrame({
        "patient_id": [pid] * len(hours), "hour": list(hours),
        "sepsis_label": [int(event is not None and h >= event) for h in hours],
    })  # fmt: skip


def hours_where(df: pl.DataFrame, column: str) -> list[int]:
    return df.filter(pl.col(column).cast(pl.Boolean))["hour"].to_list()


def test_event_in_the_middle():
    df = add_targets(patient("a", 1, 29, 20))
    assert df["T"].unique().to_list() == [20]
    assert hours_where(df, "in_risk") == list(range(2, 21))
    assert hours_where(df, "y_hazard") == [20]
    assert hours_where(df, "in_window") == list(range(1, 20))
    # 6 hours ahead counts, 7 hours ahead does not
    assert hours_where(df, "y_window") == list(range(14, 20))


def test_event_at_first_record_is_never_at_risk():
    df = add_targets(patient("a", 3, 12, 3))
    assert df["prevalent"].all()
    assert not df["in_risk"].any() and not df["in_window"].any()


def test_event_in_second_record():
    df = add_targets(patient("a", 1, 11, 2))
    assert hours_where(df, "in_risk") == [2] == hours_where(df, "y_hazard")
    assert hours_where(df, "in_window") == [1] == hours_where(df, "y_window")


def test_no_event_and_late_entry():
    df = add_targets(patient("a", 5, 20, None))
    assert df["T"].null_count() == df.height
    assert hours_where(df, "in_risk") == list(range(6, 21))
    assert hours_where(df, "in_window") == list(range(5, 15))  # window complete up to 20 - 6
    assert df["y_hazard"].sum() == df["y_window"].sum() == 0


def test_short_stay_has_no_complete_window():
    assert not add_targets(patient("a", 1, 5, None))["in_window"].any()


def test_first48_censors_everybody_at_hour_48():
    df = add_targets(pl.concat([patient("a", 1, 80, 71), patient("b", 1, 59, None)]))
    hour = df["hour"].to_numpy()
    assert hour[eligible(df, "hazard", "first48")].max() == 48
    assert hour[eligible(df, "window", "first48")].max() == 42
    assert df["y_hazard"].to_numpy()[eligible(df, "hazard", "first48")].sum() == 0


def test_time_groups():
    hour = np.array([1, 6, 7, 12, 13, 24, 25, 48, 49, 59, 60, 336])
    assert time_group(hour).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert time_group(hour, "first48").tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3]


def fake_export(n_hours: int = 12, seed: int = 0) -> pl.DataFrame:
    from sepsis_mining.features import EXPORT_COLUMNS

    rng = np.random.default_rng(seed)
    n = 2 * n_hours
    data = {c: pl.Series(rng.uniform(1, 50, n)) for c in EXPORT_COLUMNS}
    keys = {"patient_id": ["a"] * n_hours + ["b"] * n_hours, "hour": [*range(1, n_hours + 1)] * 2}
    return pl.DataFrame(keys | data)


@pytest.mark.parametrize("locf", ["capped", "unlimited"])
def test_future_rows_do_not_change_features(locf):
    df = fake_export().with_columns(
        pl.when(pl.col("hour") % 3 == 0).then("feat_hr").alias("feat_hr")
    )
    full = raw_features(df, locf).filter(pl.col("hour") <= 7)
    cut = raw_features(df.filter(pl.col("hour") <= 7), locf)
    assert full.equals(cut, null_equal=True)


def test_change_features_do_not_cross_patients():
    out = raw_features(fake_export())
    assert out.filter(pl.col("hour") <= 6)["x_d6_hr"].null_count() == 12


def test_preprocessor_uses_training_rows_only_and_leaves_no_gaps():
    raw = raw_features(fake_export(60))
    counts = ["x_lab_hours24", "x_n_vitals"]  # counts are never missing
    gaps = pl.selectors.starts_with("x_") - pl.selectors.by_name(counts)
    raw = raw.with_columns(pl.when(pl.col("hour") > 3).then(gaps).name.keep())
    train, other = raw.filter(patient_id="a"), raw.filter(patient_id="b")
    spec = FEATURE_SETS["values_missingness"]
    prep = Preprocessor(spec).fit(train)
    before = {k: dict(v) for k, v in prep.params.items()}
    z = prep.transform(other)
    assert np.isfinite(z).all()
    assert prep.params == before
    scaled = [i for i, f in enumerate(spec) if f.transform not in ("binary", "never")]
    np.testing.assert_allclose(prep.transform(train)[:, scaled].mean(0), 0, atol=1e-9)


def test_never_measured_is_distinct_from_just_measured():
    raw = pl.DataFrame(
        {"x_since_lactate": [None, 0.0, 5.0]}, schema={"x_since_lactate": pl.Float32}
    )
    since, never = (
        next(f for f in FEATURE_SETS["missingness"] if f.name == n)
        for n in ("since_lactate", "never_lactate")
    )
    prep = Preprocessor((since, never), clip=None)
    prep.params = {"since_lactate": {"mean": 0, "std": 1}, "never_lactate": {"mean": 0, "std": 1}}
    np.testing.assert_allclose(prep.transform(raw), [[-1, 1], [0, 0], [np.log(6), 0]], rtol=1e-6)


def regression_data(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 3, n)
    X = np.hstack([np.eye(3)[group], rng.normal(size=(n, 3))])
    beta = np.array([-3, -2.5, -2, 0.7, -0.4, 0.0])
    y = (rng.random(n) < hazard(X @ beta)).astype(float)
    return X, y, np.repeat(np.arange(n // 10), 10)


@pytest.mark.parametrize("link", ["logit", "cloglog"])
def test_hazard_fit_agrees_with_statsmodels(link):
    X, y, clusters = regression_data()
    names = [f"c{i}" for i in range(X.shape[1])]
    fit = fit_hazard(X, y, names, link=link, clusters=clusters, n_baseline=3)
    sm_link = sm.families.links.Logit() if link == "logit" else sm.families.links.CLogLog()
    model = sm.GLM(y, X, family=sm.families.Binomial(sm_link))
    ref = model.fit(tol=1e-12, maxiter=100)
    np.testing.assert_allclose(fit.coef, ref.params, atol=1e-6)
    np.testing.assert_allclose(fit.se, ref.bse, atol=1e-6)
    assert fit.loglik == pytest.approx(ref.llf, abs=1e-6)
    robust = model.fit(tol=1e-12, maxiter=100, cov_type="cluster", cov_kwds={"groups": clusters})
    np.testing.assert_allclose(fit.se_cluster, robust.bse, rtol=1e-6)


@pytest.mark.parametrize("link", ["logit", "cloglog"])
def test_gradient_matches_numerical_derivative(link):
    X, y, _ = regression_data(500)
    beta = np.array([-2.5, -2, -2, 0.3, 0.1, 0.2])
    numeric = approx_fprime(beta, lambda b: log_likelihood(X @ b, y, link), 1e-7)
    np.testing.assert_allclose(X.T @ score_and_weight(X @ beta, y, link)[0], numeric, atol=1e-3)


def test_ridge_shrinks_only_non_baseline_terms():
    X, y, _ = regression_data()
    names = [f"c{i}" for i in range(6)]
    plain = fit_hazard(X, y, names, n_baseline=3)
    strong = fit_hazard(X, y, names, n_baseline=3, ridge=1e6)
    assert np.abs(strong.coef[3:]).max() < 1e-3 < np.abs(plain.coef[3:]).max()
    for g in range(3):
        rows = X[:, g] == 1
        assert hazard(strong.coef[g]) == pytest.approx(y[rows].mean(), abs=1e-3)


def test_frozen_risk_moves_only_the_baseline():
    alpha = np.array([-4.0, -3.0, -3.0, -3.0, -3.0, -3.0])
    # from hour 4: hours 5, 6 use group 0 and hours 7-10 use group 1
    expected = 1 - (1 - hazard(-4.0)) ** 2 * (1 - hazard(-3.0)) ** 4
    assert frozen_risk(np.zeros(1), alpha, np.array([4]))[0] == pytest.approx(expected)


def test_leaky_risk_uses_future_rows_of_the_same_patient_only():
    h = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.9])
    patient_ids = np.array(["a", "a", "a", "a", "b", "b"])
    risk = leaky_risk(h, patient_ids, horizon=2)
    assert risk[0] == pytest.approx(1 - 0.8 * 0.7)
    assert risk[2] == pytest.approx(1 - 0.6 * 0.6)  # last hazard repeated
    assert risk[3] == pytest.approx(1 - 0.6 * 0.6)


def test_simulated_cohort_recovers_coefficients():
    df = simulate_cohort(SimParams(n=6000), np.random.default_rng(3))
    model = fit_linear(df, target="hazard", features=SIM_FEATURES, clip=None)
    beta = model.beta / model.prep.scales()
    se = model.fit.se[model.n_baseline :] / model.prep.scales()
    assert (np.abs(beta - [0.8, 0.5, 0.03]) < 4 * se).all()
    assert (
        df.group_by("patient_id")
        .agg((pl.col("last_hour") - pl.col("T")).first())["last_hour"]
        .max()
        <= 9
    )
