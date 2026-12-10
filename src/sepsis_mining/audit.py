"""Independent leakage audits: re-derive warehouse features from the export and compare.

Definitions follow dbt/sepsis_dw/models/silver/int_patient_hour_imputed.sql and
int_patient_hour_features.sql. Everything uses current and past rows of the same patient only.
"""

import polars as pl

ROLLING_VITALS = ["hr", "o2sat", "temp", "sbp", "map", "resp", "dbp"]
SPLITS = {"train", "validation", "test"}


def split_problems(splits: pl.DataFrame) -> list[str]:
    """Violations of the split contract on patient_split.parquet; [] when valid."""
    problems = []

    def check(message: str, bad: pl.Expr) -> None:
        n = splits.filter(bad).height
        if n:
            problems.append(f"{message}: {n} patient(s)")

    n_dup = splits.height - splits["patient_id"].n_unique()
    if n_dup:
        problems.append(f"patient_id is not unique: {n_dup} duplicate row(s)")
    ok_split = pl.col("split_random").is_in(SPLITS).fill_null(False)
    check("split_random null or not in train/validation/test", ~ok_split)
    check("source_set null or not in A/B", ~pl.col("source_set").is_in(["A", "B"]).fill_null(False))
    # unknown/null source_set is reported above, so it is not also a holdout violation here
    hold = pl.col("split_hospital_holdout")  # null counts as a violation (fill_null below)
    ok_hospital = (
        pl.when(pl.col("source_set") == "A")
        .then(hold.is_in(["train", "validation"]))
        .when(pl.col("source_set") == "B")
        .then(hold == "test")
        .otherwise(True)
        .fill_null(False)
    )
    check("hospital holdout violated (A -> train/validation, B -> test)", ~ok_hospital)
    train = (pl.col("split_random") == "train").fill_null(False)
    fold_ok = pl.col("cv_fold").is_between(1, 5)
    check(
        "cv_fold must be non-null in 1..5 iff split_random == train",
        train != fold_ok.fill_null(False),
    )
    return problems


def _roll(e: pl.Expr, fn: str, window: int, **kw) -> pl.Expr:
    """Rolling stat over the last `window` iculos values (RANGE window), per patient."""
    return getattr(e, f"rolling_{fn}_by")("iculos", f"{window}i", **kw).over("patient_id")


def rederive(frame: pl.DataFrame, caps: dict[str, int]) -> pl.DataFrame:
    """Recompute derived feat_* columns from the raw observed feat_<v> columns.

    Returns patient_id, iculos and the derived columns (same names as the mart).
    caps: variable -> LOCF cap in hours (hours_since <= cap keeps the carried value).
    """
    pid = "patient_id"
    cols = set(frame.columns)
    variables = [
        c.removeprefix("feat_").removesuffix("_last")
        for c in frame.columns
        if c.startswith("feat_") and c.endswith("_last") and c.removesuffix("_last") in cols
    ]
    f = frame.sort(pid, "iculos")
    locf = []
    for v in variables:
        x = pl.col(f"feat_{v}").cast(pl.Float64)
        hours = pl.col("iculos") - pl.when(x.is_not_null()).then(
            pl.col("iculos")
        ).forward_fill().over(pid)
        locf += [
            x.is_not_null().alias(f"feat_{v}_measured"),
            hours.cast(pl.Int32).alias(f"feat_{v}_hours_since"),
            pl.when(hours <= caps[v]).then(x.forward_fill().over(pid)).alias(f"feat_{v}_last"),
        ]
    f = f.select(pid, "iculos", *[pl.col(f"feat_{v}").cast(pl.Float64) for v in variables], *locf)

    rolling = []
    for v in (v for v in ROLLING_VITALS if v in variables):
        x = pl.col(f"feat_{v}")
        seen = x.is_not_null()
        for w, tag in ((6, "6h"), (24, "24h")):
            rolling += [
                _roll(x, "mean", w).alias(f"feat_{v}_mean_{tag}"),
                _roll(x, "min", w).alias(f"feat_{v}_min_{tag}"),
                _roll(x, "max", w).alias(f"feat_{v}_max_{tag}"),
                _roll(x, "std", w, min_samples=2).alias(f"feat_{v}_std_{tag}"),
                _roll(seen.cast(pl.Int64), "sum", w).alias(f"feat_{v}_count_{tag}"),
            ]
        # regr_slope(observed, iculos) from rolling sums over observed pairs only; NULL if n < 2
        t = pl.col("iculos").cast(pl.Float64)
        xt = pl.when(seen).then(t)
        n, sx = _roll(seen.cast(pl.Float64), "sum", 24), _roll(xt, "sum", 24)
        sy, sxy = _roll(x, "sum", 24), _roll(x * t, "sum", 24)
        sxx = _roll(xt * xt, "sum", 24)
        rolling.append(
            pl.when(n >= 2)
            .then((n * sxy - sx * sy) / (n * sxx - sx * sx))
            .alias(f"feat_{v}_slope_24h")
        )
        last = pl.col(f"feat_{v}_last")
        rolling += [(last - last.shift(k).over(pid)).alias(f"feat_{v}_delta_{k}h") for k in (1, 6)]
    raw = [f"feat_{v}" for v in variables]
    return f.with_columns(rolling).drop(raw)


def mismatches(
    mart: pl.DataFrame, rederived: pl.DataFrame, rtol: float = 1e-6, atol: float = 1e-9
) -> pl.DataFrame:
    """Per rederived column: rows compared and rows that differ (null vs value counts)."""
    cols = [c for c in rederived.columns if c not in ("patient_id", "iculos")]
    joined = rederived.join(
        mart.select("patient_id", "iculos", *cols), on=["patient_id", "iculos"], suffix="_mart"
    )
    rows = []
    for c in cols:
        a, b = pl.col(c).cast(pl.Float64), pl.col(f"{c}_mart").cast(pl.Float64)
        close = (a - b).abs() <= atol + rtol * b.abs()
        bad = (a.is_null() != b.is_null()) | (a.is_not_null() & b.is_not_null() & ~close)
        rows.append((c, joined.height, joined.select(bad.sum()).item()))
    return pl.DataFrame(rows, schema=["column", "n_compared", "n_mismatch"], orient="row")


def recompute_reference_stats(
    frame: pl.DataFrame, scheme: str, train_ids, features: list[str]
) -> pl.DataFrame:
    """Patient-hour weighted stats over train_ids' rows (sample std, linear quantiles)."""
    sub = frame.filter(pl.col("patient_id").is_in(list(train_ids)))
    rows = []
    for c in features:
        v = sub[c].cast(pl.Float64).drop_nulls()
        rows.append(
            {
                "split_scheme": scheme,
                "feature": c,
                "mean": v.mean(),
                "std": v.std(ddof=1),
                "median": v.quantile(0.5, interpolation="linear"),
                "p01": v.quantile(0.01, interpolation="linear"),
                "p99": v.quantile(0.99, interpolation="linear"),
                "missing_fraction": 1 - v.len() / sub.height if sub.height else None,
            }
        )
    return pl.DataFrame(rows)
