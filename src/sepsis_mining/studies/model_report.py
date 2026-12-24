"""Tables and figures that explain the linear models (tasks A2 and A3)."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl

from sepsis_mining import plots
from sepsis_mining.data import load_table
from sepsis_mining.evaluate import auroc
from sepsis_mining.features import MISSINGNESS, VALUES
from sepsis_mining.hazard import hazard
from sepsis_mining.models import LinearModel, fit_linear
from sepsis_mining.runs import start_run
from sepsis_mining.studies.common import save_table
from sepsis_mining.studies.zoo import load_model
from sepsis_mining.targets import GROUP_NAMES, eligible

FEATURES = {f.name: f for f in VALUES + MISSINGNESS}
Z = 1.959964
BINARY = ("binary", "never")
MODELS = (
    "logit_values", "logit_vm", "logit_values_48", "logit_vm_48", "hazard_values", "hazard_vm",
    "hazard_values_48", "hazard_vm_48", "cloglog_values", "cloglog_vm",
)  # fmt: skip
CASE_SEED = 2026


def meaning(name: str, ratio: float, std: float, target: str, link: str) -> str:
    """One plain sentence per coefficient."""
    f = FEATURES[name]
    what = "hourly odds of the label" if link == "logit" else "hourly rate of the label"
    if target == "window":
        what = "odds of the label within 6 hours"
    if f.transform in BINARY:
        start = f"{f.label} (yes against no)"
    elif f.transform in ("identity", "scale"):
        step = std * (f.arg or 1)
        start = f"{f.label.split(' (')[0]} higher by {step:.3g}"
    else:
        start = f"{f.label} higher by one standard deviation"
    change = f"{100 * (ratio - 1):+.0f}%"
    return f"{start}: {change} {what}, other features equal"


def coefficient_table(model: LinearModel) -> pl.DataFrame:
    fit, g = model.fit, model.n_baseline
    se = fit.se_cluster if fit.se_cluster is not None else fit.se
    rows = []
    for i, name in enumerate(fit.names):
        ratio = float(np.exp(fit.coef[i]))
        row = {
            "term": name, "coefficient": fit.coef[i], "se": fit.se[i], "se_clustered": se[i],
            "ratio": None, "low": None, "high": None, "standard_deviation": None,
            "label": name, "group": "baseline", "meaning": None,
        }  # fmt: skip
        if i < g:
            row["meaning"] = f"Risk {hazard(fit.coef[i], fit.link):.3%} for average features"
        else:
            std = model.prep.params[name]["std"]
            row |= {
                "ratio": ratio, "low": float(np.exp(fit.coef[i] - Z * se[i])),
                "high": float(np.exp(fit.coef[i] + Z * se[i])), "standard_deviation": std,
                "label": FEATURES[name].label, "group": FEATURES[name].group,
                "meaning": meaning(name, ratio, std, model.target, fit.link),
            }  # fmt: skip
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        events_per_coefficient=pl.lit(fit.n_events / len(fit.coef))
    )


def all_coefficients() -> pl.DataFrame:
    tables = (coefficient_table(load_model(m)).with_columns(model=pl.lit(m)) for m in MODELS)
    return pl.concat(tables, how="vertical_relaxed").select("model", pl.exclude("model"))


def per_hospital(train: pl.DataFrame) -> pl.DataFrame:
    """The first-48-hour hazard model fitted separately in each hospital, fixed ridge (D9).

    Both use the scaling of the pooled model, so a coefficient means the same in A and B.
    """
    parts = []
    pooled = load_model("hazard_vm_48").prep
    for h in "AB":
        model = fit_linear(train.filter(hospital=h), target="hazard", features="values_missingness",
                           fit_window="first48", ridge=1.0, prep=pooled)  # fmt: skip
        parts.append(coefficient_table(model).with_columns(hospital=pl.lit(h)))
    a, b = (p.filter(pl.col("group") != "baseline") for p in parts)
    both = a.select("term", "label", "group", "coefficient", "se_clustered").join(
        b.select("term", "coefficient", "se_clustered"), on="term", suffix="_B"
    )
    diff = pl.col("coefficient") - pl.col("coefficient_B")
    se = (pl.col("se_clustered") ** 2 + pl.col("se_clustered_B") ** 2).sqrt()
    return both.with_columns(difference=diff, z=diff / se)


def sensitivity(df: pl.DataFrame) -> pl.DataFrame:
    """Do our row and imputation rules (D2, D4, D10) change the conclusions?"""
    train = df.filter(pl.col("split") == "train")
    val = df.filter(pl.col("split") == "validation")
    base_w, base_h = load_model("logit_vm"), load_model("hazard_vm")
    kw = {"features": "values_missingness", "cluster": False}

    before_event = train["T"].is_null() | (train["hour"] < train["T"])
    window_all = fit_linear(train, target="window", mask=before_event.to_numpy(), **kw)
    until_event = train["T"].is_null() | (train["hour"] <= train["T"])
    hazard_all = fit_linear(train, target="hazard", mask=until_event.to_numpy(), **kw)
    free, _ = load_table("unlimited")
    free_train = free.filter(pl.col("split") == "train")
    free_val = free.filter(pl.col("split") == "validation")
    unlimited = fit_linear(free_train, target="hazard", **kw)

    rows = []
    for name, base, new, new_val in (
        ("D2: last 6 hours of non-septic patients count as 0", base_w, window_all, val),
        ("D4: patients positive at first record and first rows included", base_h, hazard_all, val),
        ("D10: values carried forward without a time limit", base_h, unlimited, free_val),
    ):
        mask = eligible(val, base.target)
        y, hour = val[f"y_{base.target}"].to_numpy()[mask], val["hour"].to_numpy()[mask]
        p0, p1 = base.predict(val)[mask], new.predict(new_val)[mask]
        shift = np.abs(new.beta - base.beta)
        baseline = np.abs(new.alpha - base.alpha)
        rows.append({
            "check": name, "target": base.target,
            "auroc_main": auroc(y, p0), "auroc_changed": auroc(y, p1),
            "same_hour_auroc_main": auroc(y, p0, hour),
            "same_hour_auroc_changed": auroc(y, p1, hour),
            "largest_coefficient_change": float(shift.max()),
            "feature": base.prep.names[int(shift.argmax())],
            "sign_changes_above_2_se": int(np.sum(
                (np.sign(new.beta) != np.sign(base.beta))
                & (np.abs(base.beta) > 2 * base.fit.se_cluster[base.n_baseline:])
            )),
            "largest_baseline_change": float(baseline.max()),
            "baseline_group": GROUP_NAMES[int(baseline.argmax())],
        })  # fmt: skip
    return pl.DataFrame(rows)


def case_patients(val: pl.DataFrame) -> list[str]:
    """3 septic and 3 non-septic patients drawn by seed, not by how good they look."""
    p = val.filter(~pl.col("prevalent")).unique("patient_id").sort("patient_id")
    p = p.filter(pl.col("last_hour") - pl.col("first_hour") >= 24)
    rng = np.random.default_rng(CASE_SEED)
    groups = (p.filter(pl.col("T").is_not_null()), p.filter(pl.col("T").is_null()))
    return [i for g in groups for i in rng.choice(g["patient_id"].to_numpy(), 3, replace=False)]


# --- figures -------------------------------------------------------------------------------


def figure_coefficients(table: pl.DataFrame):
    """Odds ratios of the hazard model: full window against the first 48 hours."""
    models = {
        "hazard_vm": ("All hours", plots.BLUE),
        "hazard_vm_48": ("First 48 hours", plots.ORANGE),
    }
    order = [f.name for f in (*VALUES, *MISSINGNESS)][::-1]
    fig, ax = plots.grid(1, 1, width=7.2, height=8.2)
    for (m, (label, color)), shift in zip(models.items(), (0.17, -0.17), strict=True):
        d = table.filter(pl.col("model") == m, pl.col("group") != "baseline")
        y = np.array([order.index(t) for t in d["term"]]) + shift
        plots.dots(ax, y, d["ratio"], d["low"], d["high"], color, label)
    ax.axhline(len(MISSINGNESS) - 0.5, color=plots.AXIS, lw=1)
    ax.axvline(1, color=plots.MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.set_xscale("log")
    ticks = [0.5, 0.7, 1, 1.4, 2]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_locator(plots.plt.NullLocator())
    ax.set_yticks(range(len(order)), [FEATURES[n].label for n in order], fontsize=8)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set(title="Hazard model: odds ratio per standard deviation, or yes against no",
           xlabel="Odds ratio with 95% interval (log scale)")  # fmt: skip
    ax.legend(loc="upper right")
    return fig


def figure_baseline(table: pl.DataFrame):
    fig, ax = plots.grid(1, 1, width=5.6, height=3.1)
    x = np.arange(len(GROUP_NAMES))
    for m, label, color, shift in (
        ("hazard_vm", "All hours", plots.BLUE, -0.08),
        ("hazard_vm_48", "First 48 hours", plots.ORANGE, 0.08),
    ):  # fmt: skip
        d = table.filter(pl.col("model") == m, pl.col("group") == "baseline")
        c, se = d["coefficient"].to_numpy(), d["se_clustered"].to_numpy()
        at = x[: len(c)] + shift
        ax.vlines(at, 1000 * hazard(c - Z * se), 1000 * hazard(c + Z * se), color=color, lw=1.8)
        ax.plot(at, 1000 * hazard(c), "o-", color=color, mec="white", ms=7, label=label)
    ax.set_xticks(x, GROUP_NAMES)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.yaxis.set_minor_locator(plots.plt.NullLocator())
    ax.set(title="Baseline hazard by ICU time (features at their average)", xlabel="ICU hour",
           ylabel="Events per 1,000 hours (log scale)")  # fmt: skip
    ax.legend()
    return fig


def figure_cases(val: pl.DataFrame, model: LinearModel, ids: list[str]):
    fig, axes = plots.grid(2, 3, width=10, height=2.5, sharey=True)
    for ax, pid in zip(axes.flat, ids, strict=True):
        d = val.filter(pl.col("patient_id") == pid)
        t = d["T"][0]
        ax.plot(d["hour"], 1000 * model.predict(d), color=plots.BLUE if t is None else plots.ORANGE)
        ax.set_yscale("log")
        ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        if t is not None:
            plots.reference(ax, t, "label turns positive", axis="x")
        ax.set_title(f"{pid}, {'not septic' if t is None else 'septic'}", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Hazard per 1,000 hours")
    for ax in axes[1]:
        ax.set_xlabel("ICU hour")
    return fig


def figure_scores(val: pl.DataFrame, model: LinearModel):
    """Distribution of the 6-hour risk by outcome: all hours, and only up to hour 42."""
    fig, axes = plots.grid(1, 2, width=8.6, height=2.9, sharey=True)
    mask, hour = eligible(val, "window"), val["hour"].to_numpy()
    y, p = val["y_window"].to_numpy(), model.predict(val)
    bins = np.linspace(np.log10(3e-4), 0, 50)
    for ax, title, m in (
        (axes[0], "All ICU hours", mask), (axes[1], "ICU hours 1 to 42", mask & (hour <= 42)),
    ):  # fmt: skip
        for value, color, label in (
            (0, plots.NON_SEPTIC, "No label within 6 h"), (1, plots.SEPTIC, "Label within 6 h"),
        ):  # fmt: skip
            ax.hist(np.log10(p[m & (y == value)]), bins, density=True, histtype="stepfilled",
                    color=color, alpha=0.12)  # fmt: skip
            ax.hist(np.log10(p[m & (y == value)]), bins, density=True, histtype="step", color=color,
                    lw=1.8, label=label)  # fmt: skip
        ax.set_xticks([-3, -2, -1, 0], ["0.1%", "1%", "10%", "100%"])
        ax.set(title=title, xlabel="Predicted 6-hour risk (log scale)")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    return fig


def figure_hospitals(table: pl.DataFrame):
    """Coefficients of the two hospitals side by side: clinical values, then missingness."""
    fig, axes = plots.grid(1, 2, width=11, height=5.4, sharex=False)
    for ax, title, m in (
        (axes[0], "Clinical values", pl.col("group") != "missingness"),
        (axes[1], "Missingness", pl.col("group") == "missingness"),
    ):
        d = table.filter(m)[::-1]
        y = np.arange(d.height)
        for h, suffix, shift in (("A", "", 0.16), ("B", "_B", -0.16)):
            c, se = d[f"coefficient{suffix}"], d[f"se_clustered{suffix}"]
            plots.dots(ax, y + shift, np.exp(c), np.exp(c - Z * se), np.exp(c + Z * se),
                       plots.HOSPITAL[h], f"Hospital {h}")  # fmt: skip
        ax.axvline(1, color=plots.MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
        ax.set_xscale("log")
        ticks = [0.7, 1, 1.4] if ax is axes[0] else [0.1, 0.25, 0.5, 1, 2, 4]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_locator(plots.plt.NullLocator())
        ax.set_yticks(y, d["label"], fontsize=8)
        ax.set(title=title, xlabel="Odds ratio with 95% interval (log scale)")
    axes[1].legend(loc="lower left")
    return fig


def run() -> dict[str, pl.DataFrame]:
    df, version = load_table()
    val = df.filter(pl.col("split") == "validation")
    with start_run("model_report", {"case_seed": CASE_SEED}, data_version=version) as r:
        train = df.filter(pl.col("split") == "train")
        with ThreadPoolExecutor(3) as pool:  # numpy releases the GIL while fitting
            jobs = {
                "model_coefficients": pool.submit(all_coefficients),
                "model_hospitals": pool.submit(per_hospital, train),
                "model_sensitivity": pool.submit(sensitivity, df),
            }
            out = {name: job.result() for name, job in jobs.items()}
        for name, table in out.items():
            save_table(r, table, name)
        plots.save(figure_coefficients(out["model_coefficients"]), "coefficients")
        plots.save(figure_baseline(out["model_coefficients"]), "baseline_hazard")
        plots.save(figure_cases(val, load_model("hazard_vm"), case_patients(val)), "cases")
        plots.save(figure_scores(val, load_model("logit_vm")), "risk_scores")
        plots.save(figure_hospitals(out["model_hospitals"]), "hospital_coefficients")
    return out
