"""Modelling-layer tests: no look-ahead, correct utility, correct targets, known truth recovered."""

import json

import numpy as np
import polars as pl
import pytest

from sepsis_models import metrics
from sepsis_models.data import make_labels
from sepsis_models.features import build_features
from sepsis_models.linear import fit_glm, inverse_link
from sepsis_pipeline.bronze.schema import SOURCE_COLUMNS


def fake_raw(n_patients=30, seed=0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    cat = pl.read_csv("dbt/sepsis_dw/seeds/variable_catalog.csv")
    frames = []
    for p in range(n_patients):
        n = int(rng.integers(8, 60))
        d = {"patient_id": [f"p{p:06d}"] * n, "hospital": ["AB"[p % 2]] * n}
        for r in cat.iter_rows(named=True):
            lo, hi = r["normal_low"], r["normal_high"]
            v = rng.normal((lo + hi) / 2, (hi - lo), n)
            v[rng.random(n) > (0.8 if r["category"] == "vital" else 0.15)] = np.nan
            d[r["source_column"]] = v
        d |= {
            "Age": [60.0] * n,
            "Gender": [1.0] * n,
            "Unit1": [1.0] * n,
            "Unit2": [0.0] * n,
            "HospAdmTime": [-5.0] * n,
            "ICULOS": np.arange(1.0, n + 1),
        }
        first = int(rng.integers(0, n)) if p % 3 == 0 else n
        d["SepsisLabel"] = (np.arange(n) >= first).astype(float)
        frames.append(pl.DataFrame(d))
    df = pl.concat(frames).with_columns(pl.col(pl.Float64).fill_nan(None))
    return df.select("patient_id", "hospital", *SOURCE_COLUMNS)


def test_features_never_use_future_hours():
    raw = fake_raw()
    full = build_features(raw).filter(pl.col("iculos") <= 20)
    cut = build_features(raw.filter(pl.col("ICULOS") <= 20))
    assert full.columns == cut.columns
    for c in full.columns[2:]:
        np.testing.assert_allclose(
            full[c].to_numpy(), cut[c].to_numpy(), rtol=1e-4, atol=1e-4, err_msg=c
        )


def test_features_do_not_depend_on_label_or_other_patients():
    raw = fake_raw()
    base = build_features(raw)
    assert base.equals(build_features(raw.with_columns(SepsisLabel=1 - pl.col("SepsisLabel"))))
    one = raw["patient_id"][-1]
    alone = build_features(raw.filter(pl.col("patient_id") == one))
    together = base.filter(pl.col("patient_id") == one)
    for c in alone.columns[2:]:
        np.testing.assert_allclose(
            alone[c].to_numpy(), together[c].to_numpy(), rtol=1e-4, atol=1e-4, err_msg=c
        )


def test_rolling_features_match_a_direct_computation():
    raw = fake_raw(3)
    f = build_features(raw)
    hr = raw["HR"].to_numpy()
    hr = np.where((hr >= 20) & (hr <= 300), hr, np.nan)
    t = raw["ICULOS"].to_numpy()
    pid = raw["patient_id"].to_numpy()
    for i in range(len(raw)):
        w = (pid == pid[i]) & (t <= t[i]) & (t > t[i] - 24) & ~np.isnan(hr)
        for name, fn in (("mean", np.mean), ("max", np.max)):
            got = f[f"feat_hr_{name}_24h"][i]
            assert (got is None) if not w.any() else got == pytest.approx(fn(hr[w]), rel=1e-4)
        if w.sum() >= 2:
            assert f["feat_hr_slope_24h"][i] == pytest.approx(
                np.polyfit(t[w], hr[w], 1)[0], abs=1e-3
            )


def official_utility(labels, predictions):
    """compute_prediction_utility of the challenge's evaluate_sepsis_score.py, rewritten plainly."""
    n = len(labels)
    septic = labels.any()
    ts = np.argmax(labels) + 6 if septic else np.inf
    u = 0.0
    for t in range(n):
        if t > ts + 3:
            continue
        if septic and predictions[t]:
            if t <= ts - 6:
                u += max((t - ts + 12) / 6, -0.05)
            else:
                u += 1 - (t - ts + 6) / 9
        elif predictions[t]:
            u += -0.05
        elif septic and t > ts - 6:
            u += -2 * (t - ts + 6) / 9
    return u


def test_utility_matches_the_official_definition():
    raw = fake_raw(40)
    labels = make_labels(raw)
    rng = np.random.default_rng(1)
    alarm = rng.random(len(raw)) < 0.3
    obs = best = inaction = 0.0
    for (_p,), g in labels.with_columns(pl.Series("a", alarm)).group_by("patient_id"):
        y = g["label"].to_numpy()
        ideal = np.zeros(len(y), bool)
        if y.any():
            ts = np.argmax(y) + 6
            ideal[max(0, ts - 12) : ts + 4] = True
        obs += official_utility(y, g["a"].to_numpy())
        best += official_utility(y, ideal)
        inaction += official_utility(y, np.zeros(len(y), bool))
    assert metrics.utility(alarm, labels) == pytest.approx((obs - inaction) / (best - inaction))
    assert metrics.utility(np.zeros(len(raw), bool), labels) == 0


def test_best_threshold_is_optimal():
    labels = make_labels(fake_raw(40))
    s = np.random.default_rng(2).random(len(labels)).round(2) + labels["label"].to_numpy() * 0.3
    best = metrics.utility(s >= metrics.best_threshold(s, labels), labels)
    assert best >= max(metrics.utility(s >= t, labels) for t in np.unique(s)) - 1e-9


def test_ranking_matches_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(3)
    y, s = rng.random(3000) < 0.1, rng.random(3000).round(2)
    w = rng.integers(0, 4, 3000)
    a, p = metrics.ranking(y, s, w)
    assert a == pytest.approx(roc_auc_score(y, s, sample_weight=w))
    assert p == pytest.approx(average_precision_score(y, s, sample_weight=w))


def test_targets():
    labels = make_labels(fake_raw(40))
    for (_p,), g in labels.group_by("patient_id", maintain_order=True):
        y, n = g["label"].to_numpy(), g.height
        hz, win = g["y_hazard"].to_list(), g["y_window"].to_list()
        if y.any():
            T = int(np.argmax(y))
            after = [None] * (n - T - 1)
            assert hz == ([None] * n if T == 0 else [None] + [0] * (T - 1) + [1] + after)
            assert win == [int(T - t <= 6) if t < T else None for t in range(n)]
        else:
            assert hz == [None] + [0] * (n - 1)
            assert win == [0 if t < n - 6 else None for t in range(n)]


@pytest.mark.parametrize("link", ["logit", "cloglog"])
def test_hazard_model_recovers_known_truth(link):
    """Phase 5: simulate stays from a known discrete-time hazard, rebuild the risk set, refit."""
    rng = np.random.default_rng(4)
    truth = np.array([-5.0, 0.8, 0.5, 0.3])
    n, hours = 20_000, 48
    X = np.concatenate(
        [
            np.ones((n, hours, 1)),
            rng.normal(size=(n, hours, 2)),
            np.repeat(rng.normal(size=(n, 1, 1)), hours, 1),
        ],
        axis=2,
    )
    event = rng.random((n, hours)) < inverse_link(X @ truth, link)
    at_risk = np.cumsum(event, 1) - event == 0
    beta, se = fit_glm(X[at_risk], event[at_risk].astype(float), link, ridge=0)
    assert np.all(np.abs(beta - truth) < 4 * se)
    assert se.max() < 0.03

    import statsmodels.api as sm

    lk = sm.families.links.Logit() if link == "logit" else sm.families.links.CLogLog()
    ref = sm.GLM(event[at_risk].astype(float), X[at_risk], family=sm.families.Binomial(lk)).fit()
    np.testing.assert_allclose(beta, ref.params, atol=1e-4)
    np.testing.assert_allclose(se, ref.bse, rtol=0.05)


def test_pipeline_recovers_the_simulated_hazard():
    """Simulated stays through make_labels: catches a wrong risk set, not only a wrong fit."""
    from sepsis_models import simulate

    df = simulate.simulate(20_000, seed=100)
    beta, se = simulate.fit(df, simulate.pipeline_target(df))
    z = (beta - np.array(list(simulate.TRUTH.values()))) / se
    assert np.abs(z).max() < 3.5, dict(zip(simulate.TERMS, z.round(1), strict=True))


@pytest.mark.parametrize("kind", ["Net", "LSTM", "Convolutions", "Attention"])
def test_sequence_models_are_causal(kind):
    pytest.importorskip("torch")  # only installed with the "models" extra
    from sepsis_models import gru

    make = getattr(gru, kind)
    net = make(5)
    X = np.random.default_rng(5).normal(size=(30, 5)).astype(np.float32)
    Y = X.copy()
    Y[20:] = 9
    codes = np.zeros(30, int)
    np.testing.assert_allclose(
        gru.predict(net, X, codes)[:20], gru.predict(net, Y, codes)[:20], atol=1e-6
    )


def test_raw_inputs_show_a_value_only_when_it_was_measured():
    from sepsis_models.run import raw_inputs

    raw = fake_raw(20)
    f = build_features(raw)
    stems = [c.removesuffix("_measured") for c in f.columns if c.endswith("_measured")]
    stems = [s for s in stems if not s.startswith("feat_n_")]
    order = [f"{s}_last" for s in stems] + [f"{s}_hours_since" for s in stems]
    order += ["feat_age", *[f"{s}_measured" for s in stems], "feat_iculos"]
    before = f.select(order).to_numpy().astype(np.float32)
    n = len(stems)
    Z = raw_inputs(before.copy(), n)
    seen = before[:, -1 - n : -1] == 1
    assert seen.any() and not seen.all()
    np.testing.assert_array_equal(Z[:, :n][seen], before[:, :n][seen])
    assert np.isnan(Z[:, :n][~seen]).all()
    assert (Z[:, n : 2 * n][seen] == 0).all() and (Z[:, n : 2 * n][~seen] > 0).all()
    assert not np.isnan(Z[:, n : 2 * n]).any()
    np.testing.assert_array_equal(Z[:, 2 * n :], before[:, 2 * n :])


@pytest.mark.parametrize(
    ("model", "features"),
    [("hazard_logit", "all"), ("lgbm_label", "all"), ("lstm_label", "raw")],
)
def test_max_hours_ignores_everything_later(model, features, tmp_path, monkeypatch):
    """Scrambling features and labels after the cutoff must not change the model or threshold."""
    if model.startswith("lstm"):
        pytest.importorskip("torch")
    from sepsis_models import run as runner

    raw = fake_raw(300)
    labels = make_labels(raw)
    patient = labels["patient_id"].rle_id()
    labels = labels.with_columns(
        pl.when(patient % 5 == 4)
        .then(pl.lit("validation"))
        .otherwise(pl.lit("train"))
        .alias("split"),
        (patient % 5 + 1).cast(pl.Int8).alias("cv_fold"),
    ).with_columns(
        pl.when(pl.col("cv_fold") == 4).then(5).otherwise(pl.col("cv_fold")).alias("cv_fold")
    )
    feats = build_features(raw)
    names = [c for c in feats.columns if c.startswith("feat_")]
    X = feats.select(names).to_numpy().astype(np.float32)
    late = (labels["row"] >= 20).to_numpy()
    rng = np.random.default_rng(0)
    out = []
    for scramble in (False, True):
        folder = tmp_path / str(scramble)
        folder.mkdir()
        Z, L = X.copy(), labels
        if scramble:
            Z[late] = rng.normal(size=(late.sum(), len(names)))
            flip = pl.Series(late)
            L = labels.with_columns(
                pl.when(flip).then(1 - pl.col(c)).otherwise(pl.col(c)).alias(c)
                for c in ("label", "y_hazard", "u_pos", "u_neg")
            )
        np.save(folder / "features.npy", Z)
        (folder / "features.txt").write_text("\n".join(names), encoding="utf-8")
        L.write_parquet(folder / "labels.parquet")
        monkeypatch.setattr(runner, "MINING", folder)
        monkeypatch.setattr(runner, "RESULTS", folder)
        run_id = runner.run(model, features, params={"min_data_in_leaf": 20}, max_hours=20)
        record = json.loads((folder / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))
        p = pl.read_parquet(folder / "predictions" / f"{run_id}.parquet").filter(pl.col("row") < 20)
        out.append((p["score"].to_numpy(), record["threshold"], record["validation"]["utility"]))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    assert out[0][1:] == out[1][1:]
    assert np.ptp(out[0][0]) > 0


def test_spline_is_straight_beyond_the_end_knots():
    from sepsis_models.flexible import restricted_cubic

    x = np.array([10.0, 11, 12, 13, -5, -4, -3])
    for c in restricted_cubic(x, [0, 1, 3, 6]):
        np.testing.assert_allclose(np.diff(c[:4], 2), 0, atol=1e-8)
        np.testing.assert_allclose(c[4:], 0, atol=1e-12)


def test_recent_risk_matches_a_direct_loop_and_stays_within_the_patient():
    from sepsis_models.flexible import recent_risk

    rng = np.random.default_rng(0)
    codes = np.repeat([0, 1, 2, 3], [9, 1, 5, 12])
    h = rng.uniform(0, 0.3, len(codes))
    for hours in (1, 3, 6):
        direct = [
            1 - np.prod([1 - h[j] for j in range(max(0, i - hours + 1), i + 1) if codes[j] == c])
            for i, c in enumerate(codes)
        ]
        np.testing.assert_allclose(recent_risk(h, codes, hours), direct, atol=1e-7)


def test_flexible_design_learns_only_from_the_fitted_rows():
    from sepsis_models.flexible import FlexibleDesign

    rng = np.random.default_rng(1)
    cols = {"feat_iculos": 0, "feat_hr_last": 1, "feat_lactate_last": 2}
    X = np.column_stack([rng.integers(1, 48, 500), rng.normal(80, 10, 500), rng.gamma(2, 1, 500)])
    X[rng.random(500) < 0.6, 2] = np.nan
    d = FlexibleDesign(["hr_last", "lactate_last"], curves=True, flags=True).fit(X, cols)
    whole = d(X, cols)
    assert whole.shape[1] == len(d.terms) and "lactate_last missing" in d.terms
    np.testing.assert_allclose(d(X[:7], cols), whole[:7])  # other rows make no difference
    extreme = X[:7].copy()
    extreme[:, 1] = 1e6
    assert np.isfinite(d(extreme, cols)).all() and np.abs(d(extreme, cols)).max() < 50


def test_rescale_moves_local_values_to_home():
    from sepsis_models.adapt import moments, rescale

    rng = np.random.default_rng(2)
    home, away = rng.normal(80, 10, (4000, 2)), rng.normal(95, 5, (4000, 2))
    out = rescale(away, moments(away), moments(home), np.array([False, True]))
    np.testing.assert_allclose(out[:, 0].mean(), home[:, 0].mean(), atol=1e-6)
    np.testing.assert_allclose(out[:, 0].std(), home[:, 0].std(), atol=1e-6)
    np.testing.assert_array_equal(out[:, 1], away[:, 1])


def test_personal_features_never_use_later_hours():
    from sepsis_models.personal import build_personal

    raw = fake_raw(20, seed=3)
    whole = build_personal(raw)
    hour = pl.col("ICULOS").rank("ordinal").over("patient_id")
    cut = build_personal(raw.filter(hour <= 7))
    same = whole.join(cut.select("patient_id", "iculos"), on=["patient_id", "iculos"], how="semi")
    assert cut.height == 140
    a, b = (d.drop("patient_id", "iculos").to_numpy() for d in (cut, same))
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


def test_alarm_rules_use_only_earlier_scores_of_the_same_patient():
    from sepsis_models.alarm_rules import history

    rng = np.random.default_rng(4)
    labels = pl.DataFrame({"patient_id": ["a"] * 12 + ["b"] * 9, "row": [*range(12), *range(9)]})
    score = rng.uniform(0.01, 0.5, 21)
    changed = score.copy()
    changed[7:12] = 0.9  # later hours of patient a
    one, two = history(labels, score).to_numpy(), history(labels, changed).to_numpy()
    same = np.r_[0:7, 12:21]
    np.testing.assert_allclose(one[same], two[same])
    assert not np.allclose(one[7:12], two[7:12])
