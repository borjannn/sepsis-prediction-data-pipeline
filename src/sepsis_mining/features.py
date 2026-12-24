"""Polars port of the dbt silver layer (clean -> imputed -> features).

Same rules as dbt/sepsis_dw/models/silver/*.sql, driven by the same variable_catalog.csv, so
modelling works without Docker. Every feature at hour t uses hours <= t of the same patient only
(tests/test_mining.py rebuilds truncated stays and requires identical values).

Hours are contiguous within a stay (docs/data_profile.md), so an N-hour window is N rows.
"""

import polars as pl

from sepsis_mining.paths import CATALOG
from sepsis_pipeline.bronze.schema import LABS, VITALS

ROLLING = ["hr", "o2sat", "temp", "sbp", "map", "resp", "dbp"]
SIRS = ["sirs_temp", "sirs_hr", "sirs_resp", "sirs_wbc"]
QSOFA = ["qsofa_resp", "qsofa_sbp"]
SOFA = ["sofa_coagulation", "sofa_liver", "sofa_cardiovascular", "sofa_renal", "sofa_respiratory"]
PID = "patient_id"


def catalog() -> pl.DataFrame:
    return pl.read_csv(CATALOG)


def clean(raw: pl.DataFrame) -> pl.DataFrame:
    """Rename, harmonise units, null implausible values. Never outputs the label."""
    first = lambda c: pl.col(c).first().over(PID)  # noqa: E731
    exprs = []
    for r in catalog().iter_rows(named=True):
        v = pl.col(r["source_column"])
        if r["variable"] == "fio2":
            v = pl.when((v > 1) & (v <= 100)).then(v / 100).otherwise(v)
        if r["variable"] == "calcium":
            v = pl.when(v >= 2).then(v)
        ok = v.is_between(r["valid_min"], r["valid_max"])
        exprs.append(pl.when(ok).then(v).alias(r["variable"]))
    return raw.select(
        PID,
        pl.col("ICULOS").cast(pl.Int32).alias("iculos"),
        first("Age").alias("age"),
        first("Gender").alias("gender"),
        first("HospAdmTime").alias("hosp_adm_time"),
        *exprs,
    )


def _steps(value: pl.Expr, cuts: list[tuple[float, int]], *, below: bool) -> pl.Expr:
    """Score by the first matching cut, 0 if none matches, null if the value is missing."""
    expr = pl.when(value.is_null()).then(None)
    for limit, score in cuts:
        expr = expr.when(value < limit if below else value >= limit).then(score)
    return expr.otherwise(0)


def build_features(raw: pl.DataFrame) -> pl.DataFrame:
    """raw must be sorted by (patient_id, ICULOS). Returns keys + feat_* columns (Float32)."""
    cat = catalog()
    names = cat["variable"].to_list()
    vitals = [v for v, c in cat.select("variable", "source_column").iter_rows() if c in VITALS]
    labs = [v for v, c in cat.select("variable", "source_column").iter_rows() if c in LABS]
    cap = dict(cat.select("variable", "locf_max_hours").iter_rows())
    normal = {r["variable"]: (r["normal_low"], r["normal_high"]) for r in cat.iter_rows(named=True)}
    c = pl.col
    hour = c("iculos")

    df = clean(raw)
    df = df.with_columns(
        *[c(v).is_not_null().alias(f"{v}_measured") for v in names],
        *[
            (hour - pl.when(c(v).is_not_null()).then(hour).forward_fill().over(PID)).alias(
                f"{v}_hours_since"
            )
            for v in names
        ],
    ).with_columns(
        pl.when(c(f"{v}_hours_since") <= cap[v])
        .then(c(v).forward_fill().over(PID))
        .alias(f"{v}_last")
        for v in names
    )
    last = lambda v: c(f"{v}_last")  # noqa: E731
    df = df.with_columns(
        (last("hr") / last("sbp")).alias("shock_index"),
        (last("sbp") - last("dbp")).alias("pulse_pressure"),
        pl.coalesce(last("map"), (last("sbp") + 2 * last("dbp")) / 3).alias("map_or_derived"),
        (last("bun") / last("creatinine")).alias("bun_creatinine_ratio"),
        (last("o2sat") / last("fio2")).alias("spo2_fio2_ratio"),
        pl.sum_horizontal(f"{v}_measured" for v in vitals).alias("n_vitals_measured"),
        pl.sum_horizontal(f"{v}_measured" for v in labs).alias("n_labs_measured"),
        pl.sum_horizontal(~c(v).is_between(*normal[v]).fill_null(True) for v in names).alias(
            "n_abnormal"
        ),
    )
    df = df.with_columns(
        ((last("temp") > 38) | (last("temp") < 36)).alias("sirs_temp"),
        (last("hr") > 90).alias("sirs_hr"),
        ((last("resp") > 20) | (last("paco2") < 32)).alias("sirs_resp"),
        ((last("wbc") > 12) | (last("wbc") < 4)).alias("sirs_wbc"),
        (last("resp") >= 22).alias("qsofa_resp"),
        (last("sbp") <= 100).alias("qsofa_sbp"),
        _steps(last("platelets"), [(20, 4), (50, 3), (100, 2), (150, 1)], below=True).alias(
            "sofa_coagulation"
        ),
        _steps(last("bilirubin_total"), [(12, 4), (6, 3), (2, 2), (1.2, 1)], below=False).alias(
            "sofa_liver"
        ),
        _steps(c("map_or_derived"), [(70, 1)], below=True).alias("sofa_cardiovascular"),
        _steps(last("creatinine"), [(5, 4), (3.5, 3), (2, 2), (1.2, 1)], below=False).alias(
            "sofa_renal"
        ),
        _steps(c("spo2_fio2_ratio"), [(89, 4), (214, 3), (357, 2), (512, 1)], below=True).alias(
            "sofa_respiratory"
        ),
    )
    groups = (
        ("sirs", SIRS, "sirs_count"),
        ("qsofa", QSOFA, "qsofa_partial"),
        ("sofa", SOFA, "sofa_partial"),
    )
    df = df.with_columns(
        *[
            pl.sum_horizontal(c(p).cast(pl.Int32) for p in parts).alias(out)
            for _, parts, out in groups
        ],
        *[
            pl.sum_horizontal(c(p).is_not_null() for p in parts).alias(f"{g}_components_available")
            for g, parts, _ in groups
        ],
    )
    df = df.with_columns(
        (
            c("sofa_partial") - c("sofa_partial").shift(1).rolling_min(24, min_samples=1).over(PID)
        ).alias("delta_sofa_partial_24h"),
        (c("n_labs_measured") > 0)
        .cast(pl.Int32)
        .rolling_sum(24, min_samples=1)
        .over(PID)
        .alias("lab_draw_hours_24h"),
        (hour - pl.when(c("n_labs_measured") > 0).then(hour).forward_fill().over(PID)).alias(
            "hours_since_any_lab"
        ),
        c("n_abnormal").cast(pl.Int32).cum_sum().over(PID).alias("n_abnormal_cumulative"),
        c("lactate").cum_max().forward_fill().over(PID).alias("lactate_max_so_far"),
    )
    for v in ROLLING:
        x = pl.when(c(v).is_not_null()).then(hour).cast(pl.Float64)
        s24 = lambda e: e.rolling_sum(24, min_samples=1).over(PID)  # noqa: E731
        n = c(v).is_not_null().cast(pl.Float64)
        sxx = s24(n) * s24(x * x) - s24(x) ** 2
        sxy = s24(n) * s24(x * c(v)) - s24(x) * s24(c(v))
        aggs = []
        for w in (6, 24):
            aggs += [
                c(v).rolling_mean(w, min_samples=1).over(PID).alias(f"{v}_mean_{w}h"),
                c(v).rolling_min(w, min_samples=1).over(PID).alias(f"{v}_min_{w}h"),
                c(v).rolling_max(w, min_samples=1).over(PID).alias(f"{v}_max_{w}h"),
                c(v).rolling_std(w, min_samples=2).over(PID).alias(f"{v}_std_{w}h"),
                c(v)
                .is_not_null()
                .cast(pl.Int32)
                .rolling_sum(w, min_samples=1)
                .over(PID)
                .alias(f"{v}_count_{w}h"),
            ]
        df = df.with_columns(
            *aggs,
            pl.when((s24(n) >= 2) & (sxx > 0.5)).then(sxy / sxx).alias(f"{v}_slope_24h"),
            *[(last(v) - last(v).shift(k).over(PID)).alias(f"{v}_delta_{k}h") for k in (1, 6)],
        )
    keep = [x for x in df.columns if x not in {PID, "iculos", *names}]
    return df.select(
        PID,
        "iculos",
        hour.cast(pl.Float32).alias("feat_iculos"),
        *[c(x).cast(pl.Float32).alias(f"feat_{x}") for x in keep],
    )


# --- feature groups -----------------------------------------------------------------------------


def is_process(col: str) -> bool:
    """Features describing what staff chose to measure, not the patient's physiology."""
    return col.endswith(
        ("_measured", "_hours_since", "_components_available", "_count_6h", "_count_24h")
    ) or col in {
        "feat_lab_draw_hours_24h",
        "feat_hours_since_any_lab",
        "feat_n_abnormal",
        "feat_n_abnormal_cumulative",
    }


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    feats = [x for x in columns if x.startswith("feat_")]
    physiology = [x for x in feats if not is_process(x) and x != "feat_iculos"]
    return {
        "all": feats,
        "no_time": [x for x in feats if x != "feat_iculos"],
        "physiology": physiology,
        "physiology_time": ["feat_iculos", *physiology],
        "process_time": ["feat_iculos", *[x for x in feats if is_process(x)]],
    }
