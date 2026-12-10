import polars as pl
import pytest

from sepsis_mining.audit import mismatches, recompute_reference_stats, rederive, split_problems
from sepsis_mining.data import scan_mart

VITALS = ["hr", "o2sat", "temp", "sbp", "map", "resp", "dbp"]


def _split(rows):
    return pl.DataFrame(
        rows,
        schema=["patient_id", "source_set", "split_random", "cv_fold", "split_hospital_holdout"],
        orient="row",
    )


GOOD = [
    ("a", "A", "train", 1, "train"),
    ("b", "A", "validation", None, "validation"),
    ("c", "B", "test", None, "test"),
]


def test_split_problems_valid_and_each_violation():
    assert split_problems(_split(GOOD)) == []
    bad = {
        "unique": GOOD + [GOOD[0]],
        "split_random": [("a", "A", "oops", None, "train")] + GOOD[1:],
        "holdout": [("a", "A", "train", 1, "test")] + GOOD[1:],
        "cv_fold": [("a", "A", "train", None, "train")] + GOOD[1:],
        "null split_random": [("a", "A", None, None, "train")] + GOOD[1:],
        "null holdout": [("a", "A", "train", 1, None)] + GOOD[1:],
        "null source_set": [("a", None, "train", 1, "train")] + GOOD[1:],
        "unknown source_set": [("a", "C", "train", 1, "train")] + GOOD[1:],
        "fold range": [("a", "A", "train", 6, "train")] + GOOD[1:],
    }
    for name, rows in bad.items():
        problems = split_problems(_split(rows))
        assert len(problems) == 1, (name, problems)
    assert "unique" in split_problems(_split(bad["unique"]))[0]


def _frame():
    # hr observed at iculos 1, 2, 5 (gap at 3, 4), 12; cap 6 -> last at 12 fresh again.
    # iculos 3,4 are gap hours (missing rows); 5 observed 20.
    rows = [(1, 10.0), (2, 12.0), (5, 20.0), (6, None), (12, 30.0), (13, None)]
    return pl.DataFrame(
        {
            "patient_id": ["p"] * len(rows),
            "iculos": [r[0] for r in rows],
            "feat_hr": [r[1] for r in rows],
            "feat_hr_last": [0.0] * len(rows),
        }
    )


def test_rederive_by_hand():
    out = rederive(_frame(), {"hr": 6}).sort("iculos")
    assert out["feat_hr_measured"].to_list() == [True, True, True, False, True, False]
    assert out["feat_hr_hours_since"].to_list() == [0, 0, 0, 1, 0, 1]
    assert out["feat_hr_last"].to_list() == [10.0, 12.0, 20.0, 20.0, 30.0, 30.0]
    # 6h window = iculos-5..iculos. At iculos 6: window 1..6 holds obs 10, 12, 20 -> mean 14
    assert out["feat_hr_count_6h"].to_list() == [1, 2, 3, 3, 1, 1]
    assert out["feat_hr_mean_6h"][3] == pytest.approx(14.0)
    assert out["feat_hr_min_6h"][3] == 10.0 and out["feat_hr_max_6h"][3] == 20.0
    assert out["feat_hr_std_6h"][0] is None  # one point
    assert out["feat_hr_std_6h"][1] == pytest.approx(2**0.5)
    assert out["feat_hr_slope_24h"][0] is None
    assert out["feat_hr_slope_24h"][1] == pytest.approx(2.0)
    # last-row diff by rows (lag 1): 12-10, 20-12 ...; first row null
    assert out["feat_hr_delta_1h"].to_list() == [None, 2.0, 8.0, 0.0, 10.0, 0.0]
    assert out["feat_hr_delta_6h"].to_list() == [None] * 6  # fewer than 7 rows


def test_rederive_cap_makes_last_null():
    f = pl.DataFrame(
        {
            "patient_id": ["p"] * 4,
            "iculos": [1, 2, 3, 4],
            "feat_hr": [5.0, None, None, None],
            "feat_hr_last": [0.0] * 4,
        }
    )
    out = rederive(f, {"hr": 2})
    assert out["feat_hr_last"].to_list() == [5.0, 5.0, 5.0, None]
    assert out["feat_hr_hours_since"].to_list() == [0, 1, 2, 3]


def test_rederive_never_observed():
    f = pl.DataFrame(
        {
            "patient_id": ["p"] * 2,
            "iculos": [1, 2],
            "feat_hr": [None, None],
            "feat_hr_last": [0, 0],
        },
        schema_overrides={"feat_hr": pl.Float64, "feat_hr_last": pl.Float64},
    )
    out = rederive(f, {"hr": 6})
    assert out["feat_hr_hours_since"].to_list() == [None, None]
    assert out["feat_hr_count_6h"].to_list() == [0, 0]


def test_rederive_is_past_only():
    full = rederive(_frame(), {"hr": 6}).sort("iculos")
    for k in range(1, 14):
        cut = rederive(_frame().filter(pl.col("iculos") <= k), {"hr": 6}).sort("iculos")
        assert cut.equals(full.filter(pl.col("iculos") <= k)), k


def test_mismatches_flags_altered_and_null_cells():
    a = pl.DataFrame({"patient_id": ["p"] * 3, "iculos": [1, 2, 3], "x": [1.0, 2.0, None]})
    assert mismatches(a, a)["n_mismatch"].to_list() == [0]
    b = a.with_columns(pl.Series("x", [1.0, 2.5, 3.0]))
    out = mismatches(a, b)
    assert out.columns == ["column", "n_compared", "n_mismatch"]
    assert out.row(0) == ("x", 3, 2)


def test_recompute_reference_stats_hand():
    f = pl.DataFrame({"patient_id": ["a", "a", "b", "c"], "feat_x": [1.0, 3.0, None, 100.0]})
    s = recompute_reference_stats(f, "random", ["a", "b"], ["feat_x"]).row(0, named=True)
    assert s["mean"] == 2.0 and s["median"] == 2.0
    assert s["std"] == pytest.approx(2**0.5)
    assert s["p01"] == pytest.approx(1.02)
    assert s["missing_fraction"] == pytest.approx(1 / 3)


# ---- real export ----
@pytest.mark.export
def test_real_split_is_valid(export_dir):
    assert split_problems(pl.read_parquet(export_dir / "patient_split.parquet")) == []


def _caps(export_dir):
    d = pl.read_csv(export_dir / "data_dictionary.csv").filter(
        pl.col("locf_cap_hours").is_not_null()
    )
    return dict(zip(d["source_variable"], d["locf_cap_hours"], strict=True))


@pytest.mark.export
def test_real_rederivation_matches_mart(export_dir):
    ids = (scan_mart(export_dir).select("patient_id").unique().sort("patient_id").collect())[
        "patient_id"
    ].sample(200, seed=7)
    mart = scan_mart(export_dir).filter(pl.col("patient_id").is_in(ids.implode())).collect()
    out = mismatches(mart, rederive(mart, _caps(export_dir)))
    assert out.height > 34 * 3
    assert out.filter(pl.col("n_mismatch") > 0).is_empty(), out.filter(pl.col("n_mismatch") > 0)


FEATURES = [
    "feat_hr", "feat_map", "feat_resp", "feat_temp", "feat_lactate", "feat_creatinine",
    "feat_wbc", "feat_platelets", "feat_age", "feat_sofa_partial",
]  # fmt: skip


def _scheme_ids(split, scheme, which="train"):
    if scheme == "random":
        return split.filter(pl.col("split_random") == which)["patient_id"]
    return split.filter(pl.col("split_hospital_holdout") == which)["patient_id"]


@pytest.mark.export
def test_real_reference_stats_are_train_only(export_dir):
    split = pl.read_parquet(export_dir / "patient_split.parquet")
    exported = pl.read_parquet(export_dir / "train_reference_stats.parquet")
    mart = scan_mart(export_dir).select(["patient_id", *FEATURES]).collect()
    for scheme in ["random", "hospital_holdout"]:
        want = exported.filter(pl.col("split_scheme") == scheme).sort("feature")
        want = want.filter(pl.col("feature").is_in(FEATURES))
        got = recompute_reference_stats(mart, scheme, _scheme_ids(split, scheme), FEATURES)
        got = got.sort("feature")
        for col in ["mean", "std", "median", "p01", "p99", "missing_fraction"]:
            assert got[col].to_list() == pytest.approx(want[col].to_list(), rel=1e-9, abs=1e-12)
    # Train-only claim: exported stats differ from stats over ALL patients of each scheme
    # (and from validation patients), for every one of the features.
    for scheme in ["random", "hospital_holdout"]:
        want = exported.filter(
            (pl.col("split_scheme") == scheme) & pl.col("feature").is_in(FEATURES)
        ).sort("feature")
        everyone = recompute_reference_stats(
            mart, scheme, mart["patient_id"].unique(), FEATURES
        ).sort("feature")
        assert (everyone["mean"] != want["mean"]).all(), scheme
    val = recompute_reference_stats(
        mart, "random", _scheme_ids(split, "random", "validation"), FEATURES
    ).sort("feature")
    want = exported.filter((pl.col("split_scheme") == "random") & pl.col("feature").is_in(FEATURES))
    want = want.sort("feature")
    for feat, v_mean, v_med, e_mean, e_med in zip(
        want["feature"], val["mean"], val["median"], want["mean"], want["median"], strict=False
    ):
        assert v_mean != pytest.approx(e_mean, rel=1e-9) or v_med != pytest.approx(e_med), feat
