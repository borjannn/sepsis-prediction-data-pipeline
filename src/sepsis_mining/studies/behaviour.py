"""ICU-time artefact (B7), calibration and alarm timing (M5): what the scores mean in practice."""

import numpy as np
import polars as pl

from sepsis_mining import plots
from sepsis_mining.alarms import policy_score
from sepsis_mining.config import CONFIGS, TABLES, load_config
from sepsis_mining.evaluate import Bootstrap, calibration, calibration_curve, interval
from sepsis_mining.runs import Run
from sepsis_mining.studies.common import save_table
from sepsis_mining.studies.pitfalls import SEED, rows_of
from sepsis_mining.studies.zoo import BY_NAME, load_model, risk
from sepsis_mining.targets import GROUP_NAMES, time_group

HONEST = "logit_vm"
TIME_MODELS = ("hour_rule", "sirs", "logit_time", "logit_vm_notime", "logit_values", "logit_vm",
               "hazard_vm", "lgbm_vm", "lgbm_all")  # fmt: skip
ALARM_MODELS = {"logit_vm": plots.BLUE, "lgbm_all": plots.ORANGE, "hour_rule": plots.AQUA}
PERIODS = {"utility_to_48h": ("Hours 1–48", plots.BLUE), "utility_49_59h": ("49–59", plots.AQUA),
           "utility_from_60h": ("60 and later", plots.ORANGE)}  # fmt: skip


def time_artefact(r: Run, split: str) -> pl.DataFrame:
    """Everything needed is in the comparison table; this puts the time question side by side."""
    models = pl.read_csv(TABLES / f"{split}_models.csv", infer_schema_length=None)
    order = pl.DataFrame({"model": TIME_MODELS})
    columns = ["model", "label", "auroc", "auroc_low", "auroc_high", "auroc_same_hour",
               "auroc_same_hour_low", "auroc_same_hour_high", "utility", "utility_low",
               "utility_high", *PERIODS]  # fmt: skip
    table = order.join(models.select(columns), on="model", how="inner", maintain_order="left")
    save_table(r, table, f"{split}_time_artefact")
    fig, (a, b) = plots.grid(1, 2, width=10.5, height=3.6, sharey=True)
    y = np.arange(table.height)[::-1]
    for metric, color, name, shift in (
        ("auroc", plots.BLUE, "All pairs", 0.12),
        ("auroc_same_hour", plots.ORANGE, "Pairs at the same ICU hour", -0.12),
    ):
        plots.dots(a, y + shift, table[metric], table[f"{metric}_low"], table[f"{metric}_high"],
                   color, name)  # fmt: skip
    plots.reference(a, 0.5, None, axis="x")
    a.set_yticks(y, table["label"])
    a.set(title="Ranking of the 6-hour target", xlabel="AUROC with 95% interval")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
    # contributions can be negative, so positive and negative parts are stacked separately
    positive, negative = np.zeros(table.height), np.zeros(table.height)
    for column, (name, color) in PERIODS.items():
        v = table[column].to_numpy()
        left = np.where(v >= 0, positive, negative)
        b.barh(y, v, left=left, height=0.5, color=color, label=name, edgecolor="white", lw=1.5)
        positive, negative = positive + np.maximum(v, 0), negative + np.minimum(v, 0)
    for yi, u, x in zip(y, table["utility"], positive, strict=True):
        b.annotate(f"{u:.3f}", (x, yi), xytext=(4, 0), textcoords="offset points", va="center",
                   fontsize=8.5)  # fmt: skip
    b.axvline(0, color=plots.AXIS, lw=1)
    b.set(title="Challenge utility by ICU period", xlabel="Contribution to normalised utility")
    b.set_xlim(None, float(positive.max()) * 1.18)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3)
    plots.save(fig, f"{split}_time_artefact")
    return table


def calibration_study(r: Run, split: str, reps: int = 300) -> pl.DataFrame:
    """Is the honest model's 6-hour risk right on average: overall, by ICU time, by hospital?"""
    rows = rows_of(split).filter("in_window")
    y, hour = rows["y_window"].to_numpy(), rows["hour"].to_numpy()
    group, hospital = time_group(hour), rows["hospital"].to_numpy()
    p = load_model(HONEST).predict(rows)
    patient = rows["patient_id"].to_numpy()
    boot = Bootstrap.create(patient, reps, SEED)
    masks = {"All hours": np.ones(len(y), bool)}
    masks |= {f"ICU {name}": group == k for k, name in enumerate(GROUP_NAMES)}
    masks |= {f"Hospital {h}": hospital == h for h in "AB"}
    out = []
    for name, m in masks.items():
        low, high = interval(boot.ratio(y[m].astype(float), p[m], patient[m]))
        out.append({"subset": name, "rows": int(m.sum()), "events_ahead": int(y[m].sum())}
                   | calibration(y[m], p[m])
                   | {"observed_expected_low": low, "observed_expected_high": high})  # fmt: skip
    table = save_table(r, pl.DataFrame(out), f"{split}_calibration")
    fig, (a, b) = plots.grid(1, 2, width=8.8, height=3.5)
    lim = (1e-3, 0.3)
    a.plot(lim, lim, color=plots.MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
    for h in "AB":
        m = hospital == h
        c = pl.DataFrame(calibration_curve(y[m], p[m]))
        a.vlines(c["mean_risk"], c["low"].clip(lim[0]), c["high"], color=plots.HOSPITAL[h], lw=1.5)
        a.plot(c["mean_risk"], c["observed"], "o-", color=plots.HOSPITAL[h], mec="white", ms=7,
               label=f"Hospital {h}")  # fmt: skip
    a.set(title="Calibration in tenths of predicted risk", xscale="log", yscale="log", xlim=lim,
          ylim=lim, xlabel="Mean predicted 6-hour risk", ylabel="Observed share")  # fmt: skip
    ticks = [0.001, 0.01, 0.1]
    a.set_xticks(ticks, ["0.1%", "1%", "10%"])
    a.set_yticks(ticks, ["0.1%", "1%", "10%"])
    a.legend(loc="upper left")
    d = table[::-1]
    at = np.arange(d.height)
    plots.dots(b, at, d["observed_expected"], d["observed_expected_low"],
               d["observed_expected_high"], plots.BLUE)  # fmt: skip
    plots.reference(b, 1, None, axis="x")
    b.set_yticks(at, d["subset"])
    b.set(title="Observed events / expected events", xlabel="Ratio with 95% interval")
    plots.save(fig, f"{split}_calibration")
    return table


def alarm_study(r: Run, split: str, burden: float = 0.20) -> pl.DataFrame:
    """Lead time of the first alarm for models that alarm the same share of healthy patients."""
    rows = rows_of(split)
    choices = load_config(CONFIGS / "final.yaml")["models"]
    patient = rows["patient_id"].to_numpy()
    onset = pl.col("T") + 6
    fig, axes = plots.grid(1, 2, width=9.6, height=3.1)
    lead_rows = []
    for name, color in ALARM_MODELS.items():
        spec = BY_NAME[name]
        score = risk(spec, None if spec.kind == "rule" else load_model(name), rows)
        threshold = choices[name]["burden_thresholds"][str(burden)]
        alarm = policy_score(score, patient, "latched") >= threshold
        first = (
            rows.with_columns(alarm=pl.Series(alarm))
            .filter(pl.col("T").is_not_null() & ~pl.col("prevalent"))
            .group_by("patient_id")
            .agg(pl.col("T").first(), pl.col("last_hour").first(),
                 first=pl.col("hour").filter(pl.col("alarm")).min())
            .with_columns(lead=onset - pl.col("first"))
        )  # fmt: skip
        # share of the septic patients in a group alarmed at least x hours before clinical onset
        grid = np.arange(-9, 61)
        for group, members, ax, style in (
            ("all", first, axes[0], "-"),
            ("label by hour 48", first.filter(pl.col("T") <= 48), axes[1], "-"),
            ("label after hour 48", first.filter(pl.col("T") > 48), axes[1], "--"),
        ):
            leads = members["lead"].drop_nulls().to_numpy()
            share = np.array([(leads >= x).sum() / members.height for x in grid])
            ax.plot(grid, 100 * share, color=color, ls=style, label=spec.label)
            lead_rows += [
                {"model": name, "group": group, "patients": members.height,
                 "hours_before_onset": int(x), "share_already_alarmed": float(v)}
                for x, v in zip(grid, share, strict=True)
            ]  # fmt: skip
    for ax, title in zip(
        axes, ("All septic patients", "Label by hour 48 (solid) or later (dashed)"), strict=True
    ):
        ax.axvspan(-3, 12, color=plots.GRID, alpha=0.6, lw=0, zorder=0)
        ax.set(title=title, xlabel="Hours before clinical onset", ylim=(0, 100))
        ax.invert_xaxis()
    axes[0].set_ylabel("% of septic patients already alarmed")
    axes[0].legend(loc="upper left")
    table = save_table(r, pl.DataFrame(lead_rows), f"{split}_lead_time")
    plots.save(fig, f"{split}_lead_time")
    return table
