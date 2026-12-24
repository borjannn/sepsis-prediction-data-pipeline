"""Exploration of the training patients (docs/mining/PLAN.md, task B2)."""

import numpy as np
import polars as pl
from scipy.stats import beta

from sepsis_mining import plots
from sepsis_mining.config import ROOT
from sepsis_mining.data import latest_export, load_table
from sepsis_mining.runs import start_run
from sepsis_mining.studies.common import save_table
from sepsis_mining.targets import GROUP_NAMES, time_group

CATALOG = ROOT / "dbt" / "sepsis_dw" / "seeds" / "variable_catalog.csv"
TRAJECTORY = {
    "hr": "Heart rate (beats/min)", "resp": "Respiratory rate (/min)",
    "temp": "Temperature (°C)", "map": "Mean arterial pressure (mmHg)",
    "wbc": "White cells (10³/µL)", "lactate": "Lactate (mmol/L)",
}  # fmt: skip


def exact_interval(k: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clopper-Pearson 95% interval for a proportion."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    low = np.where(k > 0, beta.ppf(0.025, np.maximum(k, 1e-9), n - k + 1), 0.0)
    high = np.where(k < n, beta.ppf(0.975, k + 1, np.maximum(n - k, 1e-9)), 1.0)
    return low, high


def patients(df: pl.DataFrame) -> pl.DataFrame:
    return df.group_by("patient_id", maintain_order=True).agg(
        pl.col("hospital", "split", "T", "first_hour", "last_hour", "prevalent").first(),
        pl.col("x_age", "x_male", "x_preicu_hours").first(),
        hours=pl.len(), positive_hours=pl.col("sepsis_label").cast(pl.Int64).sum(),
    ).with_columns(septic=pl.col("T").is_not_null())  # fmt: skip


def counts(p: pl.DataFrame) -> pl.DataFrame:
    """Patients, hours and labels: the only table that uses all patients."""
    return (
        p.group_by("split", "hospital")
        .agg(
            patients=pl.len(), patient_hours=pl.col("hours").sum(),
            septic_patients=pl.col("septic").sum(),
            septic_pct=100 * pl.col("septic").mean(),
            already_positive_at_first_record=pl.col("prevalent").sum(),
            positive_hours=pl.col("positive_hours").sum(),
            positive_hours_pct=100 * pl.col("positive_hours").sum() / pl.col("hours").sum(),
        ).sort("split", "hospital")
    )  # fmt: skip


def hospital_comparison(train: pl.DataFrame) -> pl.DataFrame:
    def median_iqr(c: str) -> pl.Expr:
        q = [pl.col(c).quantile(v) for v in (0.5, 0.25, 0.75)]
        return pl.format("{} ({}-{})", *[x.round(1) for x in q])

    rows = {
        "Patients": pl.len(),
        "Septic, %": (100 * pl.col("septic").mean()).round(1),
        "Age, median (IQR)": median_iqr("x_age"),
        "Male, %": (100 * pl.col("x_male").mean()).round(1),
        "Hours in hospital before ICU, median (IQR)": median_iqr("x_preicu_hours"),
        "Hours recorded, median (IQR)": median_iqr("hours"),
        "Hours recorded, 99th percentile": pl.col("hours").quantile(0.99),
        "Record starts after ICU hour 1, %": (100 * (pl.col("first_hour") > 1).mean()).round(1),
        "Hour of first positive label, median": pl.col("T").median(),
    }
    out = train.group_by("hospital").agg(**{k: v.cast(pl.String) for k, v in rows.items()})
    a, b = (out.filter(hospital=h).drop("hospital").row(0) for h in "AB")
    return pl.DataFrame({"characteristic": list(rows), "A": a, "B": b})


def event_rates(risk: pl.DataFrame) -> pl.DataFrame:
    """Events per 1,000 at-risk hours by ICU-time group and hospital."""
    out = (
        risk.with_columns(group=pl.Series(time_group(risk["hour"].to_numpy())))
        .group_by("hospital", "group")
        .agg(at_risk_hours=pl.len(), events=pl.col("y_hazard").cast(pl.Int64).sum())
        .sort("hospital", "group")
    )
    low, high = exact_interval(out["events"], out["at_risk_hours"])
    return out.with_columns(
        icu_hours=pl.Series([GROUP_NAMES[g] for g in out["group"]]),
        per_1000=1000 * pl.col("events") / pl.col("at_risk_hours"),
        low=pl.Series(1000 * low), high=pl.Series(1000 * high),
    )  # fmt: skip


def incidence(risk: pl.DataFrame) -> pl.DataFrame:
    """1 - Kaplan-Meier (record end = censoring) and cumulative incidence (record end = competing).

    Within one hour the event is counted before the end of the record.
    """
    ends = pl.col("T").is_null() & (pl.col("hour") == pl.col("last_hour"))
    t = (
        risk.group_by("hospital", "hour")
        .agg(n=pl.len(), d=pl.col("y_hazard").cast(pl.Int64).sum(), left=ends.sum())
        .sort("hospital", "hour")
    )
    parts = []
    for (_,), g in t.group_by("hospital", maintain_order=True):
        n, d, left = (g[c].to_numpy().astype(float) for c in ("n", "d", "left"))
        km = np.cumprod(1 - d / n)
        still_in = np.cumprod((1 - d / n) * (1 - left / np.maximum(n - d, 1)))
        before = np.r_[1.0, still_in[:-1]]
        cif = np.cumsum(before * d / n)
        parts.append(
            g.with_columns(one_minus_km=pl.Series(1 - km), cumulative_incidence=pl.Series(cif))
        )
    return pl.concat(parts)


def matched_difference(train: pl.DataFrame, value: str, max_hour: int = 59) -> pl.DataFrame:
    """Septic minus non-septic mean at the same hospital and ICU hour, by hours before the label.

    Each septic patient adds one row per lag, so the standard error is over patients.
    """
    d = train.filter(
        ~pl.col("prevalent") & (pl.col("hour") <= max_hour) & pl.col(value).is_not_null()
    )
    reference = (
        d.filter(pl.col("T").is_null()).group_by("hospital", "hour")
        .agg(control=pl.col(value).mean(), n_control=pl.len()).filter(pl.col("n_control") >= 30)
    )  # fmt: skip
    return (
        d.filter(pl.col("T").is_not_null())
        .with_columns(lag=pl.col("hour") - pl.col("T"))
        .filter(pl.col("lag").is_between(-24, 6))
        .join(reference, on=["hospital", "hour"])
        .with_columns(diff=pl.col(value) - pl.col("control"))
        .group_by("lag")
        .agg(patients=pl.len(), septic=pl.col(value).mean(), control=pl.col("control").mean(),
             difference=pl.col("diff").mean(), se=pl.col("diff").std() / pl.len().sqrt())
        .sort("lag")
    )  # fmt: skip


def measurement(wide: pl.DataFrame, catalog: pl.DataFrame) -> pl.DataFrame:
    """How often each variable is measured: hospitals, outcome groups, and before the label."""
    names = catalog["variable"].to_list()
    m = [f"feat_{v}_measured" for v in names]
    pct = [pl.col(c).cast(pl.Float64).mean() * 100 for c in m]

    def column(frame: pl.DataFrame, name: str) -> pl.Series:
        return pl.Series(name, frame.select(pct).row(0))

    d = wide.filter(~pl.col("prevalent"))
    before = d.filter((pl.col("hour") <= 59) & (pl.col("T") - pl.col("hour")).is_between(1, 12))
    control = (
        d.filter(pl.col("T").is_null() & (pl.col("hour") <= 59))
        .group_by("hospital", "hour").agg(pl.col(c).cast(pl.Float64).mean() for c in m)
    )  # fmt: skip
    matched = before.select("hospital", "hour").join(control, on=["hospital", "hour"])
    return catalog.select("variable", "display_name", "category").with_columns(
        column(wide.filter(hospital="A"), "hospital_A_pct"),
        column(wide.filter(hospital="B"), "hospital_B_pct"),
        column(wide.filter(pl.col("T").is_null()), "nonseptic_pct"),
        column(wide.filter(pl.col("T").is_not_null()), "septic_pct"),
        column(before, "septic_12h_before_label_pct"),
        column(matched, "nonseptic_same_hour_pct"),
    )


def measurement_by_hour(wide: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    cols = [f"feat_{v}_measured" for v in names]
    return (
        wide.filter(pl.col("hour") <= 59).group_by("hospital", "hour")
        .agg(pl.col(c).cast(pl.Float64).mean() * 100 for c in cols)
        .rename(dict(zip(cols, names, strict=True))).sort("hospital", "hour")
    )  # fmt: skip


# --- figures -------------------------------------------------------------------------------


def figure_artefact(p: pl.DataFrame, rates: pl.DataFrame, inc: pl.DataFrame):
    fig, (a, b, c) = plots.grid(1, 3, width=11, height=3.2)
    for septic, color, name in (
        (False, plots.NON_SEPTIC, "Not septic"), (True, plots.SEPTIC, "Septic"),
    ):  # fmt: skip
        ends = p.filter(septic=septic).group_by("last_hour").len().sort("last_hour")
        full = pl.DataFrame(
            {"last_hour": range(1, 121)}, schema={"last_hour": ends.schema["last_hour"]}
        )
        ends = full.join(ends, on="last_hour", how="left").fill_null(0)
        a.plot(ends["last_hour"], ends["len"], color=color, label=name)
    plots.reference(a, 60, "hour 60", axis="x")
    a.set(title="Records ending at each ICU hour", xlabel="ICU hour of last record",
          ylabel="Training patients")  # fmt: skip
    a.legend(loc="center right")
    x = np.arange(len(GROUP_NAMES))
    for h, shift in (("A", -0.12), ("B", 0.12)):
        r = rates.filter(hospital=h)
        b.vlines(x + shift, r["low"], r["high"], color=plots.HOSPITAL[h], lw=1.8)
        b.plot(x + shift, r["per_1000"], "o", color=plots.HOSPITAL[h], mec="white", ms=7,
               label=f"Hospital {h}")  # fmt: skip
    b.set_xticks(x, GROUP_NAMES)
    b.set(
        title="Event rate",
        xlabel="ICU hour",
        ylabel="Events per 1,000 at-risk hours",
        ylim=(0, None),
    )
    b.legend(loc="upper left")
    d = inc.filter((pl.col("hospital") == "A") & (pl.col("hour") <= 168))
    c.plot(d["hour"], d["one_minus_km"], color=plots.BLUE, label="1 − Kaplan–Meier")
    c.plot(d["hour"], d["cumulative_incidence"], color=plots.ORANGE, label="Cumulative incidence")
    plots.reference(c, 60, None, axis="x")
    c.set(
        title="Estimated risk of sepsis, hospital A",
        xlabel="ICU hour",
        ylabel="Probability",
        ylim=(0, 1),
    )
    c.legend(loc="lower right", bbox_to_anchor=(1, 0.1))
    return fig


def figure_missingness(m: pl.DataFrame, by_hour: pl.DataFrame):
    fig, (a, b) = plots.grid(1, 2, width=10, height=5.6, width_ratios=[1.3, 1])
    d = m.sort(pl.max_horizontal("hospital_A_pct", "hospital_B_pct"))
    y = np.arange(d.height)
    a.hlines(y, d["hospital_A_pct"], d["hospital_B_pct"], color=plots.AXIS, lw=1.5, zorder=1)
    for h in "AB":
        a.plot(d[f"hospital_{h}_pct"], y, "o", color=plots.HOSPITAL[h], mec="white", ms=7,
               label=f"Hospital {h}")  # fmt: skip
    a.set_yticks(y, d["display_name"], fontsize=7.5)
    a.set(title="Hours in which each variable is measured", xlabel="% of patient-hours")
    a.legend(loc="lower right")
    for h in "AB":
        g = by_hour.filter(hospital=h)
        b.plot(g["hour"], g["lactate"], color=plots.HOSPITAL[h], ls="--", label=f"Lactate, {h}")
        b.plot(g["hour"], g["creatinine"], color=plots.HOSPITAL[h], label=f"Creatinine, {h}")
    b.set(title="Lab testing over the stay", xlabel="ICU hour", ylim=(0, None))
    b.set_ylabel("% of patients tested in the hour")
    b.legend()
    return fig


def figure_trajectories(series: dict[str, pl.DataFrame]):
    fig, axes = plots.grid(2, 3, width=10, height=2.6, sharex=True)
    for ax, (name, label) in zip(axes.flat, TRAJECTORY.items(), strict=True):
        d = series[name]
        ax.fill_between(d["lag"], d["septic"] - 1.96 * d["se"], d["septic"] + 1.96 * d["se"],
                        color=plots.SEPTIC, alpha=0.15, lw=0)  # fmt: skip
        ax.plot(d["lag"], d["septic"], color=plots.SEPTIC, label="Septic")
        ax.plot(
            d["lag"],
            d["control"],
            color=plots.NON_SEPTIC,
            label="Not septic, same hour and hospital",
        )
        plots.reference(ax, 0, None, axis="x")
        ax.set_title(label, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Hours from first positive label")
    axes[0, 0].legend(fontsize=7.5)
    return fig


def run() -> dict[str, pl.DataFrame]:
    df, version = load_table()
    catalog = pl.read_csv(CATALOG)
    out: dict[str, pl.DataFrame] = {}
    with start_run("eda", {"max_hour_matched": 59}, data_version=version) as r:
        p = patients(df)
        out["eda_counts"] = counts(p)
        p, train = p.filter(split="train"), df.filter(pl.col("split") == "train")
        out["eda_hospitals"] = hospital_comparison(p)
        risk = train.filter("in_risk")
        out["eda_event_rates"] = event_rates(risk)
        out["eda_incidence"] = incidence(risk)
        last = pl.col("last_hour").cut([42, 60, 72, 168]).cast(pl.String)
        ends = p.group_by("hospital", "septic", last_hour=last).len("patients")
        out["eda_record_ends"] = ends.sort("hospital", "septic", "last_hour")
        out["eda_last_hours"] = (
            p.group_by("last_hour", "septic").len("patients").sort("last_hour", "septic")
        )
        measured = [f"feat_{v}_measured" for v in catalog["variable"]]
        values = [f"feat_{v}_last" for v in TRAJECTORY]
        wide = (
            pl.scan_parquet(latest_export() / "ml_features_patient_hour", hive_partitioning=False)
            .filter(pl.col("meta_split_random") == "train")
            .select("patient_id", pl.col("iculos").alias("hour"), *measured, *values)
            .collect()
            .join(
                train.select("patient_id", "hour", "hospital", "T", "prevalent"),
                on=["patient_id", "hour"],
            )
        )
        out["eda_measurement"] = measurement(wide, catalog)
        out["eda_measurement_by_hour"] = measurement_by_hour(
            wide, ["lactate", "creatinine", "wbc", "hr"]
        )
        series = {v: matched_difference(wide, f"feat_{v}_last") for v in TRAJECTORY}
        out["eda_trajectories"] = pl.concat(
            [s.with_columns(variable=pl.lit(v)) for v, s in series.items()]
        )
        for name, table in out.items():
            save_table(r, table, name)
        plots.save(figure_artefact(p, out["eda_event_rates"], out["eda_incidence"]), "artefact")
        plots.save(
            figure_missingness(out["eda_measurement"], out["eda_measurement_by_hour"]),
            "missingness",
        )
        plots.save(figure_trajectories(series), "trajectories")
    return out
