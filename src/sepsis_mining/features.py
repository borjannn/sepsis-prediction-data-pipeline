"""The small, clinically chosen feature set (D8-D11).

A feature is a transformation of one raw column (`x_*` in the analysis table). Raw columns hold
values in clinical units and may be missing; imputation, clipping, transformation and scaling
happen in preprocess.py, fitted on training rows only.
"""

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class Feature:
    name: str
    raw: str
    transform: str  # see preprocess.TRANSFORMS
    group: str
    label: str
    arg: float = 0.0
    impute: bool = True


def _f(name, raw, transform, group, label, arg=0.0, impute=True) -> Feature:
    return Feature(name, raw, transform, group, label, arg, impute)


VALUES: tuple[Feature, ...] = (
    _f("age10", "x_age", "scale", "static", "Age (per 10 years)", 10),
    _f("male", "x_male", "binary", "static", "Male"),
    _f("log_preicu", "x_preicu_hours", "log1p", "static", "Hours in hospital before ICU (log)"),
    _f("hr", "x_hr", "identity", "vital", "Heart rate"),
    _f("resp", "x_resp", "identity", "vital", "Respiratory rate"),
    _f("spo2", "x_spo2", "identity", "vital", "SpO2"),
    _f("map", "x_map", "identity", "vital", "Mean arterial pressure"),
    _f("sbp", "x_sbp", "identity", "vital", "Systolic pressure"),
    _f("temp_high", "x_temp_max24", "above", "temperature",
       "Max temperature above 37.5, 24 h", 37.5),
    _f("temp_low", "x_temp_min24", "below", "temperature",
       "Min temperature below 36.5, 24 h", 36.5),
    _f("d6_hr", "x_d6_hr", "identity", "trend", "Heart rate change, 6 h"),
    _f("d6_resp", "x_d6_resp", "identity", "trend", "Respiratory rate change, 6 h"),
    _f("d6_map", "x_d6_map", "identity", "trend", "Mean arterial pressure change, 6 h"),
    _f("wbc_high", "x_wbc", "log_above", "blood count", "WBC above 12 (log)", 12),
    _f("wbc_low", "x_wbc", "log_below", "blood count", "WBC below 4 (log)", 4),
    _f("log_platelets", "x_platelets", "log", "blood count", "Platelets (log)"),
    _f("log_creatinine", "x_creatinine", "log", "organ function", "Creatinine (log)"),
    _f("log_bun", "x_bun", "log", "organ function", "Blood urea nitrogen (log)"),
    _f("log_bilirubin", "x_bilirubin", "log", "organ function", "Total bilirubin (log)"),
    _f("log_lactate", "x_lactate", "log", "organ function", "Lactate (log)"),
    _f("fio2", "x_fio2", "identity", "gas exchange", "FiO2"),
    _f("ph", "x_ph", "identity", "gas exchange", "pH"),
    _f("log_glucose", "x_glucose", "log", "gas exchange", "Glucose (log)"),
)  # fmt: skip

_MISSINGNESS_LABS = {
    "lactate": "Lactate", "wbc": "WBC", "creatinine": "Creatinine",
    "bilirubin": "Bilirubin", "platelets": "Platelets", "ph": "pH",
}  # fmt: skip

MISSINGNESS: tuple[Feature, ...] = (
    *(
        _f(f"since_{k}", f"x_since_{k}", "since", "missingness",
           f"{v}: hours since measured (log)", impute=False)
        for k, v in _MISSINGNESS_LABS.items()
    ),
    *(
        _f(f"never_{k}", f"x_since_{k}", "never", "missingness",
           f"{v}: never measured yet", impute=False)
        for k, v in _MISSINGNESS_LABS.items()
    ),
    _f("lab_hours24", "x_lab_hours24", "identity", "missingness",
       "Hours with a lab draw, last 24 h", impute=False),
    _f("n_vitals", "x_n_vitals", "identity", "missingness",
       "Vital signs measured this hour", impute=False),
)  # fmt: skip

FEATURE_SETS: dict[str, tuple[Feature, ...]] = {
    "values": VALUES,
    "values_missingness": VALUES + MISSINGNESS,
    "missingness": MISSINGNESS,
    "time_only": (),
}

# warehouse variable -> raw column, for "last value" features
_LAST = {
    "hr": "x_hr", "resp": "x_resp", "o2sat": "x_spo2", "sbp": "x_sbp", "wbc": "x_wbc",
    "platelets": "x_platelets", "creatinine": "x_creatinine", "bun": "x_bun",
    "bilirubin_total": "x_bilirubin", "lactate": "x_lactate", "fio2": "x_fio2", "ph": "x_ph",
    "glucose": "x_glucose",
}  # fmt: skip
_SINCE = {
    "lactate": "lactate", "wbc": "wbc", "creatinine": "creatinine",
    "bilirubin_total": "bilirubin", "platelets": "platelets", "ph": "ph",
}  # fmt: skip

EXPORT_COLUMNS = sorted(
    {"feat_age", "feat_gender", "feat_hosp_adm_time", "feat_temp_max_24h", "feat_temp_min_24h",
     "feat_lab_draw_hours_24h", "feat_n_vitals_measured", "feat_sirs_count"}
    | {f"feat_{v}{s}" for v in (*_LAST, "map", "dbp") for s in ("", "_last")}
    | {f"feat_{v}_hours_since" for v in _SINCE}
)  # fmt: skip


def raw_features(df: pl.DataFrame, locf: str = "capped") -> pl.DataFrame:
    """Export columns -> raw `x_*` columns. Rows must be sorted by patient_id, hour.

    locf: 'capped' uses the pipeline's limits (D10); 'unlimited' carries values forward without
    a limit (sensitivity check). Only current and past rows of the same patient are used.
    """
    if locf not in ("capped", "unlimited"):
        raise ValueError(f"unknown locf {locf!r}")

    def last(v: str) -> pl.Expr:
        if locf == "capped":
            return pl.col(f"feat_{v}_last")
        return pl.col(f"feat_{v}").forward_fill().over("patient_id")

    df = df.with_columns(
        x_age=pl.col("feat_age"),
        x_male=pl.col("feat_gender").cast(pl.Float32),
        x_preicu_hours=(-pl.col("feat_hosp_adm_time")).clip(lower_bound=0),
        x_map=pl.coalesce(last("map"), (last("sbp") + 2 * last("dbp")) / 3),
        x_temp_max24=pl.col("feat_temp_max_24h"),
        x_temp_min24=pl.col("feat_temp_min_24h"),
        x_lab_hours24=pl.col("feat_lab_draw_hours_24h"),
        x_n_vitals=pl.col("feat_n_vitals_measured"),
        sirs=pl.col("feat_sirs_count"),
        **{raw: last(v) for v, raw in _LAST.items()},
        **{f"x_since_{k}": pl.col(f"feat_{v}_hours_since") for v, k in _SINCE.items()},
    ).with_columns(
        # Hours are contiguous, so six rows back is six hours back.
        (pl.col(f"x_{v}") - pl.col(f"x_{v}").shift(6).over("patient_id")).alias(f"x_d6_{v}")
        for v in ("hr", "resp", "map")
    )
    return df.with_columns(pl.col("^x_.*$").cast(pl.Float32))


def raw_columns(features: tuple[Feature, ...] = VALUES + MISSINGNESS) -> list[str]:
    return list(dict.fromkeys(f.raw for f in features))


def dictionary() -> pl.DataFrame:
    """One row per model feature: how it is made and in which feature sets it is used."""
    rows = []
    for f in VALUES + MISSINGNESS:
        sets = [name for name, fs in FEATURE_SETS.items() if f in fs]
        rows.append({
            "feature": f.name, "description": f.label, "group": f.group, "raw_column": f.raw,
            "transform": f.transform, "argument": f.arg or None,
            "missing_values": "training median" if f.impute else "own category or never missing",
            "feature_sets": ", ".join(sets),
        })  # fmt: skip
    return pl.DataFrame(rows)
