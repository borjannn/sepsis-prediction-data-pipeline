import math

import polars as pl
import pytest

from sepsis_mining.data import scan_mart
from sepsis_mining.eda import crude_hazard, kaplan_meier, onset_aligned, smd, univariate_auroc
from sepsis_mining.targets import add_targets


def test_kaplan_meier():
    km = kaplan_meier([2, 3, 3, 5, 7], [1, 1, 0, 1, 0])
    assert km.columns == ["time", "at_risk", "events", "survival"]
    rows = km.rows()
    assert [r[:3] for r in rows] == [(2, 5, 1), (3, 4, 1), (5, 2, 1)]
    assert [r[3] for r in rows] == pytest.approx([0.8, 0.6, 0.3])


def test_smd():
    assert smd([1, 2, 3], [2, 3, 4, None]) == pytest.approx(-1.0)


def test_univariate_auroc():
    df = pl.DataFrame(
        {
            "y": [0, 0, 1, 1, 1],
            "x": [0.1, 0.4, 0.35, 0.8, None],
            "b": [False, False, True, True, True],
        }
    ).with_columns((-pl.col("x")).alias("nx"))
    out = univariate_auroc(df, ["x", "nx", "b"], "y").to_dicts()
    x, nx, b = out
    assert x["feature"] == "x" and x["n"] == 4 and x["direction"] == "higher"
    assert x["auroc"] == pytest.approx(0.75) and x["discrimination"] == pytest.approx(0.75)
    assert nx["auroc"] == pytest.approx(0.25) and nx["discrimination"] == pytest.approx(0.75)
    assert nx["direction"] == "lower"
    assert b["n"] == 5 and b["auroc"] == pytest.approx(1.0)


def test_crude_hazard(mini_mart):
    out = crude_hazard(add_targets(mini_mart), "feat_icu_time_group").sort("feat_icu_time_group")
    assert out.columns == ["feat_icu_time_group", "rows", "events", "hazard"]
    d = {r["feat_icu_time_group"]: r for r in out.to_dicts()}
    assert (d["0-6"]["rows"], d["0-6"]["events"]) == (15, 2)
    assert (d["7-12"]["rows"], d["7-12"]["events"]) == (9, 1)
    assert out["rows"].sum() == 24 and out["events"].sum() == 3
    assert d["0-6"]["hazard"] == pytest.approx(2 / 15)
    crude_hazard(add_targets(mini_mart).lazy(), "feat_icu_time_group")


@pytest.fixture
def aligned_frame():
    rows = []
    for pid, start, n, x in [("p_non", 1, 10, None), ("p_sep", 3, 12, 100), ("p_early", 1, 6, 50)]:
        for i in range(n):
            iculos = start + i
            rows.append((pid, iculos, float(iculos if x is None else x)))
    onset = {"p_sep": 8, "p_early": 3}
    labelled = [
        (p, i, x, int(p in onset and i - dict(p_sep=3, p_early=1)[p] >= onset[p]))
        for p, i, x in rows
    ]
    df = pl.DataFrame(labelled, schema=["patient_id", "iculos", "x", "label_sepsis"], orient="row")
    return add_targets(df)


def test_onset_aligned(aligned_frame):
    out = onset_aligned(aligned_frame, "x", before=2, after=1).sort("rel")
    assert out.columns == [
        "rel",
        "n",
        "septic_mean",
        "septic_median",
        "septic_q25",
        "septic_q75",
        "baseline_mean",
    ]
    assert out["rel"].to_list() == [-2, -1, 0, 1]
    m2 = out.filter(pl.col("rel") == -2).row(0, named=True)
    assert m2["n"] == 2 and m2["septic_median"] == 75 and m2["baseline_mean"] == pytest.approx(5.5)
    r0 = out.filter(pl.col("rel") == 0).row(0, named=True)
    assert r0["baseline_mean"] == pytest.approx(4)  # p_sep iculos 11 has no baseline
    onset_aligned(aligned_frame.lazy(), "x", before=2, after=1)


def test_onset_aligned_baseline_only_over_observed_rows(aligned_frame):
    # p_sep has no value at iculos 10 (rel -1): it must not contribute a baseline there either.
    df = aligned_frame.with_columns(
        pl.when((pl.col("patient_id") == "p_sep") & (pl.col("iculos") == 10))
        .then(None)
        .otherwise(pl.col("x"))
        .alias("x")
    )
    m1 = onset_aligned(df, "x", before=2, after=1).filter(pl.col("rel") == -1).row(0, named=True)
    assert m1["septic_mean"] == pytest.approx(50)  # only p_early observed
    assert m1["baseline_mean"] == pytest.approx(3)  # p_early iculos 3 only


@pytest.mark.export
def test_real_export_baseline_table(export_dir):
    out = crude_hazard(add_targets(scan_mart(export_dir)), "feat_icu_time_group")
    got = {r["feat_icu_time_group"]: (r["rows"], r["events"]) for r in out.to_dicts()}
    assert got == {
        "0-6": (220_079, 706),
        "7-12": (235_339, 266),
        "13-24": (426_383, 379),
        "25-48": (516_115, 509),
        ">48": (129_310, 1_072),
    }


@pytest.mark.export
def test_real_export_hospital_rows(export_dir):
    out = (
        add_targets(scan_mart(export_dir))
        .group_by("meta_hospital")
        .agg(
            pl.col("label_hazard_at_risk").sum().alias("hazard"),
            pl.col("label_hazard_event").sum().alias("events"),
            pl.col("label_y6_in_train").sum().alias("y6_rows"),
            (pl.col("label_y6") & pl.col("label_y6_in_train")).sum().alias("pos"),
        )
        .collect()
    )
    d = {r["meta_hospital"]: r for r in out.to_dicts()}
    assert (d["A"]["hazard"], d["A"]["events"], d["A"]["y6_rows"], d["A"]["pos"]) == (
        774_869,
        1_790,
        661_803,
        8_894,
    )
    assert (d["B"]["hazard"], d["B"]["events"], d["B"]["y6_rows"], d["B"]["pos"]) == (
        752_357,
        1_142,
        638_067,
        5_185,
    )


def test_univariate_auroc_degenerate_columns():
    df = pl.DataFrame(
        {
            "y": [0, 0, 1, 1],
            "allnull": [None, None, None, None],
            "one_class": [None, None, 0.2, 0.9],
            "ok": [0.1, 0.2, 0.3, 0.4],
        },
        schema_overrides={"allnull": pl.Float64},
    )
    out = univariate_auroc(df.lazy(), ["allnull", "one_class", "ok"], "y").to_dicts()
    assert out[0]["n"] == 0 and out[0]["auroc"] is None and out[0]["direction"] is None
    assert out[1]["n"] == 2 and out[1]["discrimination"] is None
    assert out[2]["auroc"] == pytest.approx(1.0)


def test_smd_degenerate_inputs():
    assert math.isnan(smd([1, 1, 1], [2, 2, 2]))  # zero pooled variance
    assert math.isnan(smd([1], [2, 3, 4]))  # too few values
    assert math.isnan(smd([None, None], [2, 3]))
