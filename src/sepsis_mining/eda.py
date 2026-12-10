"""Descriptive helpers for the EDA notebooks. Polars-vectorised; DataFrame or LazyFrame in."""

import math

import polars as pl
from sklearn.metrics import roc_auc_score


def _eager(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    return frame.collect() if isinstance(frame, pl.LazyFrame) else frame


def kaplan_meier(durations, events) -> pl.DataFrame:
    """Kaplan-Meier estimate; one row per event time (time, at_risk, events, survival)."""
    df = pl.DataFrame({"time": durations, "event": events}).with_columns(
        pl.col("event").cast(pl.Int64)
    )
    per_time = (
        df.group_by("time")
        .agg(pl.len().alias("n"), pl.col("event").sum().alias("events"))
        .sort("time")
        .with_columns((pl.col("n").sum() - pl.col("n").cum_sum() + pl.col("n")).alias("at_risk"))
        .filter(pl.col("events") > 0)
    )
    return per_time.select(
        "time",
        "at_risk",
        "events",
        (1 - pl.col("events") / pl.col("at_risk")).cum_prod().alias("survival"),
    )


def smd(a, b) -> float:
    """Standardised mean difference (mean_a - mean_b) / sqrt((var_a + var_b) / 2); nulls dropped."""
    sa, sb = pl.Series(a).drop_nulls(), pl.Series(b).drop_nulls()
    if len(sa) < 2 or len(sb) < 2:
        return math.nan
    pooled = (sa.var() + sb.var()) / 2
    return float((sa.mean() - sb.mean()) / math.sqrt(pooled)) if pooled > 0 else math.nan


def univariate_auroc(frame, cols, y: str) -> pl.DataFrame:
    """Per-column AUROC against `y` on that column's non-null rows."""
    df = _eager(frame.select([*cols, y]))
    rows = []
    for c in cols:
        d = df.select(pl.col(c).cast(pl.Float64), pl.col(y)).drop_nulls()
        if d[y].n_unique() < 2:  # empty or single-class: AUROC undefined
            rows.append((c, d.height, None, None, None))
            continue
        auc = float(roc_auc_score(d[y], d[c]))
        rows.append((c, d.height, auc, max(auc, 1 - auc), "higher" if auc >= 0.5 else "lower"))
    schema = ["feature", "n", "auroc", "discrimination", "direction"]
    types = [pl.String, pl.Int64, pl.Float64, pl.Float64, pl.String]
    return pl.DataFrame(rows, schema=dict(zip(schema, types, strict=True)), orient="row")


def crude_hazard(frame, by: str) -> pl.DataFrame:
    """Events / at-risk rows per `by` group of an `add_targets` frame."""
    out = (
        frame.filter(pl.col("label_hazard_at_risk"))
        .group_by(by)
        .agg(
            pl.len().alias("rows"),
            pl.col("label_hazard_event").sum().alias("events"),
        )
        .with_columns((pl.col("events") / pl.col("rows")).alias("hazard"))
        .sort(by)
    )
    return _eager(out)


def onset_aligned(frame, col: str, before: int = 48, after: int = 6) -> pl.DataFrame:
    """Septic `col` by hours relative to onset, vs an iculos-matched non-septic baseline."""
    septic = pl.col("label_onset_row_idx").is_not_null()
    base = frame.filter(~septic).group_by("iculos").agg(pl.col(col).mean().alias("baseline"))
    out = (
        frame.filter(septic)
        .with_columns((pl.col("row_idx") - pl.col("label_onset_row_idx")).alias("rel"))
        .filter(pl.col("rel").is_between(-before, after))
        .join(base, on="iculos", how="left")
        .group_by("rel")
        .agg(
            pl.len().alias("n"),
            pl.col(col).mean().alias("septic_mean"),
            pl.col(col).median().alias("septic_median"),
            pl.col(col).quantile(0.25).alias("septic_q25"),
            pl.col(col).quantile(0.75).alias("septic_q75"),
            # same rows as septic_mean: skip rows where the septic value is missing
            pl.col("baseline").filter(pl.col(col).is_not_null()).mean().alias("baseline_mean"),
        )
        .sort("rel")
    )
    return _eager(out)
