"""Pitfall experiments (docs/mining/PLAN.md, Phase 7). Each changes one thing at a time.

Everything is developed on validation patients. The same functions score the test split once,
from studies/final.py. The row-split experiment never uses the test split.
"""

import pickle
from concurrent.futures import ThreadPoolExecutor

import lightgbm as lgb
import numpy as np
import polars as pl

from sepsis_mining import plots
from sepsis_mining.data import latest_export, load_table
from sepsis_mining.evaluate import Bootstrap, auroc, average_precision, interval
from sepsis_mining.features import FEATURE_SETS
from sepsis_mining.gbm import PARAMS
from sepsis_mining.hazard import fit_hazard, hazard
from sepsis_mining.models import design
from sepsis_mining.preprocess import Preprocessor
from sepsis_mining.risk import leaky_risk
from sepsis_mining.runs import Run
from sepsis_mining.studies.common import save_table
from sepsis_mining.studies.zoo import ZOO, load_model
from sepsis_mining.targets import eligible

SEED = 2026
MISSINGNESS_TREES = 100
SETS = ("values", "values_missingness", "missingness")
SET_LABEL = {"values": "Values", "values_missingness": "Values + missingness",
             "missingness": "Missingness only", "time_only": "ICU time only"}  # fmt: skip

SET_STYLE = (("values", plots.BLUE, 0.13), ("values_missingness", plots.ORANGE, -0.13))
ARM_STYLE = (("patient split", plots.BLUE, 0.12), ("row split", plots.ORANGE, -0.12))


def rows_of(split: str) -> pl.DataFrame:
    return load_table()[0].filter(pl.col("split") == split)


def _row(point: float, samples: np.ndarray) -> dict[str, float]:
    low, high = interval(samples)
    return {"estimate": point, "low": low, "high": high}


# --- A6: cumulative-hazard leakage ------------------------------------------------------------


def leakage(r: Run, split: str, reps: int = 1000) -> pl.DataFrame:
    """Same fitted hazard, same rows: chained with real future values, or with frozen values."""
    rows = rows_of(split)
    mask = rows["in_window"].to_numpy()
    y, hour = rows["y_window"].to_numpy()[mask], rows["hour"].to_numpy()[mask]
    patient = rows["patient_id"].to_numpy()
    boot = Bootstrap.create(patient, reps, SEED)
    out = []
    for fs, suffix in (("values", "values"), ("values_missingness", "vm")):
        model = load_model(f"hazard_{suffix}")
        risks = {
            "leaky": leaky_risk(model.predict(rows), patient)[mask],
            "frozen": model.frozen(rows)[mask],
            "logistic": load_model(f"logit_{suffix}").predict(rows)[mask],
        }
        for metric, point, sampled in (
            ("auroc", lambda p: auroc(y, p), lambda p: boot.auroc(y, p, patient[mask])),
            ("auprc", lambda p: average_precision(y, p),
             lambda p: boot.average_precision(y, p, patient[mask])),
            ("auroc_same_hour", lambda p: auroc(y, p, hour),
             lambda p: boot.auroc(y, p, patient[mask], hour)),
        ):  # fmt: skip
            points = {k: point(p) for k, p in risks.items()}
            samples = {k: sampled(p) for k, p in risks.items()}
            key = {"feature_set": fs, "metric": metric}
            out += [key | {"risk": k} | _row(points[k], samples[k]) for k in risks]
            for other in ("frozen", "logistic"):
                gap = _row(points["leaky"] - points[other], samples["leaky"] - samples[other])
                out.append(key | {"risk": f"leaky - {other}"} | gap)
    table = save_table(r, pl.DataFrame(out), f"{split}_leakage")
    fig, axes = plots.grid(1, 3, width=11, height=2.7)
    names = {
        "leaky": "Leaky: real future values",
        "frozen": "Honest: values frozen",
        "logistic": "Honest: logistic model",
    }
    metrics = {"auroc": "AUROC", "auroc_same_hour": "Same-hour AUROC", "auprc": "AUPRC"}

    def panel(ax, rows: list[pl.Expr], labels: list[str], title: str) -> None:
        for fs, color, shift in SET_STYLE:
            for i, row in enumerate(rows):
                e = table.filter(row, pl.col("feature_set") == fs).row(0, named=True)
                plots.dots(ax, [-i + shift], [e["estimate"]], e["low"], e["high"], color,
                           SET_LABEL[fs] if i == 0 else None)  # fmt: skip
        ax.set_yticks([-i for i in range(len(rows))], labels)
        ax.set_ylim(-len(rows) + 0.4, 0.6)
        ax.set_title(title)

    for ax, metric in zip(axes, ("auroc", "auroc_same_hour"), strict=False):
        rows = [(pl.col("metric") == metric) & (pl.col("risk") == k) for k in names]
        panel(ax, rows, list(names.values()) if ax is axes[0] else [""] * 3, metrics[metric])
    rows = [(pl.col("metric") == m) & (pl.col("risk") == "leaky - frozen") for m in metrics]
    panel(axes[2], rows, list(metrics.values()), "Leaky minus frozen, same patients")
    plots.reference(axes[2], 0, None, axis="x")
    plots.legend_below(fig, axes[0])
    plots.save(fig, f"{split}_leakage")
    return table


# --- M4: patient split against row split ------------------------------------------------------

FLEXIBLE = PARAMS | {"num_leaves": 255, "min_data_in_leaf": 20, "learning_rate": 0.1}
FLEXIBLE_TREES = 200


def row_split(r: Run, n_rows: int = 400_000, reps: int = 1000) -> pl.DataFrame:
    """Do rows of the evaluated patients in the training set inflate results? Validation only.

    Evaluation rows are identical in both arms (E1). The leaky arm swaps some of its training
    rows for the other rows (E2) of the same evaluation patients.
    """
    df, _ = load_table()
    spec = FEATURE_SETS["values_missingness"]
    out = []
    for target in ("y_window", "sepsis_label"):
        use = pl.col("in_window") if target == "y_window" else pl.lit(True)
        outside = df.filter(pl.col("split") == "train", use)
        inside = df.filter(pl.col("split") == "validation", use)
        rng = np.random.default_rng(SEED)
        half = rng.random(inside.height) < 0.5
        e1, e2 = inside.filter(pl.Series(half)), inside.filter(pl.Series(~half))
        order = rng.permutation(outside.height)[:n_rows]
        arms = {
            "patient split": outside[np.sort(order)],
            "row split": pl.concat([outside[np.sort(order[: n_rows - e2.height])], e2]),
        }
        y = e1[target].to_numpy().astype(int)
        patient = e1["patient_id"].to_numpy()
        boot = Bootstrap.create(patient, reps, SEED)
        scores: dict[tuple[str, str], np.ndarray] = {}
        for arm, train in arms.items():
            prep = Preprocessor(spec).fit(train)
            X, names, g = design(train, prep, "full")
            X1 = design(e1, prep, "full")[0]
            t = train[target].to_numpy().astype(float)
            fit = fit_hazard(X, t, names, n_baseline=g)
            scores["Logistic regression", arm] = hazard(X1 @ fit.coef)
            data = lgb.Dataset(X.astype(np.float32), t)
            booster = lgb.train(FLEXIBLE, data, FLEXIBLE_TREES)
            scores["Flexible trees", arm] = booster.predict(X1.astype(np.float32), num_threads=6)
        for model in ("Logistic regression", "Flexible trees"):
            a, b = scores[model, "patient split"], scores[model, "row split"]
            for metric, point, sampled in (
                ("auroc", auroc, boot.auroc), ("auprc", average_precision, boot.average_precision),
            ):  # fmt: skip
                pa, pb = point(y, a), point(y, b)
                sa, sb = sampled(y, a, patient), sampled(y, b, patient)
                key = {"target": target, "model": model, "metric": metric}
                out += [
                    key | {"arm": "patient split"} | _row(pa, sa),
                    key | {"arm": "row split"} | _row(pb, sb),
                    key | {"arm": "inflation"} | _row(pb - pa, sb - sa),
                ]
        # Balanced evaluation set: same model, same scores, other prevalence (guide, §"metrics").
        p = scores["Logistic regression", "patient split"]
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        keep = np.r_[pos, rng.choice(neg, len(pos), replace=False)]
        for metric, point in (("auroc", auroc), ("auprc", average_precision)):
            out.append({"target": target, "model": "Logistic regression", "metric": metric,
                        "arm": "patient split, evaluated on a balanced 50/50 sample",
                        "estimate": point(y[keep], p[keep]), "low": None,
                        "high": None})  # fmt: skip
    table = save_table(r, pl.DataFrame(out, infer_schema_length=None), "validation_row_split")
    fig, axes = plots.grid(1, 2, width=8.6, height=2.3, sharey=True)
    for ax, metric, title in ((axes[0], "auroc", "AUROC"), (axes[1], "auprc", "AUPRC")):
        labels = []
        for i, (model, target) in enumerate(
            (m, t)
            for m in ("Logistic regression", "Flexible trees")
            for t in ("y_window", "sepsis_label")
        ):  # fmt: skip
            labels.append(f"{model}, {'next 6 h' if target == 'y_window' else 'SepsisLabel'}")
            d = table.filter(model=model, target=target, metric=metric)
            for arm, color, shift in (
                ("patient split", plots.BLUE, 0.12),
                ("row split", plots.ORANGE, -0.12),
            ):
                e = d.filter(arm=arm).row(0, named=True)
                plots.dots(ax, [3 - i + shift], [e["estimate"]], e["low"], e["high"], color,
                           f"{arm.capitalize()}" if i == 0 else None)  # fmt: skip
        ax.set_yticks([3, 2, 1, 0], labels)
        ax.set_title(title)
    plots.legend_below(fig, axes[1])
    plots.save(fig, "validation_row_split")
    return table


# --- B6: missingness across hospitals ---------------------------------------------------------


def _fit_missingness(train: pl.DataFrame, features: str, kind: str):
    rows = train.filter(pl.Series(eligible(train, "window")))
    prep = Preprocessor(FEATURE_SETS[features]).fit(rows)  # training hospital only (D12)
    X, names, g = design(rows, prep, "full")
    y = rows["y_window"].to_numpy().astype(float)
    if kind == "logistic":
        return prep, fit_hazard(X, y, names, ridge=1.0, n_baseline=g).coef, len(rows), int(y.sum())
    booster = lgb.train(PARAMS, lgb.Dataset(X.astype(np.float32), y), MISSINGNESS_TREES)
    return prep, booster, len(rows), int(y.sum())


def _predict_missingness(model, rows: pl.DataFrame) -> np.ndarray:
    prep, fitted = model[:2]
    X = design(rows, prep, "full")[0]
    if isinstance(fitted, np.ndarray):
        return hazard(X @ fitted)
    return fitted.predict(X.astype(np.float32), num_threads=6)


def fit_missingness() -> None:
    """Train on hospital A, B, and on A reduced to as many septic patients as B."""
    train = rows_of("train")
    patients = train.unique("patient_id").sort("patient_id")
    events = {
        h: patients.filter(pl.col("hospital") == h, ~pl.col("prevalent"))["T"].count() for h in "AB"
    }
    a = patients.filter(pl.col("hospital") == "A")
    rng = np.random.default_rng(SEED)
    keep = []
    for part in (a.filter(pl.col("T").is_not_null()), a.filter(pl.col("T").is_null())):
        n = round(part.height * events["B"] / events["A"])
        keep += rng.choice(part["patient_id"].to_numpy(), n, replace=False).tolist()
    cohorts = {
        "A": train.filter(hospital="A"), "B": train.filter(hospital="B"),
        "A, reduced": train.filter(pl.col("patient_id").is_in(keep)),
    }  # fmt: skip
    jobs = [(c, f, k) for c in cohorts for f in SETS for k in ("logistic", "trees")
            if c != "A, reduced" or k == "logistic"]  # fmt: skip
    with ThreadPoolExecutor(3) as pool:
        fitted = list(pool.map(lambda j: _fit_missingness(cohorts[j[0]], j[1], j[2]), jobs))
    ZOO.mkdir(parents=True, exist_ok=True)
    (ZOO / "missingness.pkl").write_bytes(pickle.dumps(dict(zip(jobs, fitted, strict=True))))


def missingness(r: Run, split: str, reps: int = 1000) -> pl.DataFrame:
    models = pickle.loads((ZOO / "missingness.pkl").read_bytes())
    rows = rows_of(split).filter("in_window")
    out, boots = [], {}
    for test in "AB":
        e = rows.filter(hospital=test)
        y, hour, patient = (e[c].to_numpy() for c in ("y_window", "hour", "patient_id"))
        boot = Bootstrap.create(patient, reps, SEED)
        for (train, fs, kind), model in models.items():
            p = _predict_missingness(model, e)
            key = {"model": kind, "train": train, "test": test}
            for metric, block in (("auroc", None), ("auroc_same_hour", hour)):
                point, samples = auroc(y, p, block), boot.auroc(y, p, patient, block)
                boots[kind, train, test, fs, metric] = point, samples
                out.append(key | {"metric": metric, "feature_set": fs} | _row(point, samples))
        for kind, train in {(k, t) for t, _, k in models}:
            for metric in ("auroc", "auroc_same_hour"):
                (pa, sa), (pb, sb) = (boots[kind, train, test, f, metric] for f in SETS[1::-1])
                out.append({"model": kind, "train": train, "test": test, "metric": metric,
                            "feature_set": "gain from missingness"}
                           | _row(pa - pb, sa - sb))  # fmt: skip
    order = ["model", "metric", "train", "test", "feature_set"]
    table = save_table(r, pl.DataFrame(out).sort(order), f"{split}_missingness")
    fig, axes = plots.grid(1, 2, width=9, height=2.8, sharey=True)
    cells = [("A", "A"), ("B", "B"), ("A", "B"), ("B", "A")]
    for ax, metric, title in (
        (axes[0], "auroc", "Change in AUROC"),
        (axes[1], "auroc_same_hour", "Change in same-hour AUROC"),
    ):  # fmt: skip
        for kind, name, color, shift in (
            ("logistic", "Logistic regression", plots.BLUE, 0.12),
            ("trees", "Boosted trees", plots.ORANGE, -0.12),
        ):  # fmt: skip
            d = table.filter(model=kind, metric=metric, feature_set="gain from missingness")
            for i, (a, b) in enumerate(cells):
                e = d.filter(train=a, test=b).row(0, named=True)
                plots.dots(ax, [3 - i + shift], [e["estimate"]], e["low"], e["high"], color,
                           name if i == 0 else None)  # fmt: skip
        ax.axvline(0, color=plots.MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
        ax.set_yticks([3, 2, 1, 0], [f"Train {a}, test {b}" for a, b in cells])
        ax.set_title(title)
    plots.legend_below(fig, axes[0])
    plots.save(fig, f"{split}_missingness")
    return table


# --- Extra: the recipe behind some very high published scores ----------------------------------

RECIPE = ("hr", "o2sat", "temp", "map", "resp", "bun", "chloride", "creatinine", "glucose", "hct",
          "hgb", "wbc", "platelets")  # fmt: skip


def recipe(r: Run, reps: int = 500) -> pl.DataFrame:
    """Balance the hourly rows, split them at random, fit a random forest on SepsisLabel.

    These are the steps and variables described by Khoushabar and Ghafariasl (arXiv 2407.08107).
    It is our reading of their text, not their code. Training and validation patients only.
    """
    from sklearn.ensemble import RandomForestClassifier

    keep = ["patient_id", "iculos", "label_sepsis", "feat_age", "feat_hosp_adm_time"]
    rows = (
        pl.scan_parquet(latest_export() / "ml_features_patient_hour", hive_partitioning=False)
        .filter(pl.col("meta_split_random").is_in(["train", "validation"]))
        .select(*keep, *(f"feat_{v}_last" for v in RECIPE)).collect().sort("patient_id", "iculos")
    )  # fmt: skip
    rng = np.random.default_rng(SEED)
    features = [c for c in rows.columns if c not in ("patient_id", "label_sepsis")]
    y = rows["label_sepsis"].cast(pl.Int8).to_numpy()
    patient = rows["patient_id"].to_numpy()
    ids = np.unique(patient)
    test_ids = rng.choice(ids, len(ids) // 5, replace=False)
    by_patient = np.isin(patient, test_ids)
    positive = np.flatnonzero(y == 1)
    negative = rng.choice(np.flatnonzero(y == 0), len(positive), replace=False)
    balanced = np.zeros(len(y), bool)
    balanced[np.r_[positive, negative]] = True
    by_row = rng.random(len(y)) < 0.2

    X = rows.select(features).cast(pl.Float32).to_numpy()
    out = []

    def fit_and_score(name: str, train: np.ndarray, tests: dict[str, np.ndarray], cols) -> None:
        median = np.nanmedian(X[train], axis=0)
        filled = np.where(np.isnan(X), median, X)[:, cols]
        forest = RandomForestClassifier(300, min_samples_leaf=1, n_jobs=4, random_state=SEED)
        forest.fit(filled[train], y[train])
        for label, m in tests.items():
            p = forest.predict_proba(filled[m])[:, 1]
            boot = Bootstrap.create(patient[m], reps, SEED)
            out.append({"split": name, "evaluated_on": label, "rows": int(m.sum()),
                        "positive_share": float(y[m].mean()), "auprc": average_precision(y[m], p),
                        "accuracy": float(((p >= 0.5) == y[m]).mean())}
                       | _row(auroc(y[m], p), boot.auroc(y[m], p, patient[m])))  # fmt: skip

    everything = list(range(len(features)))
    identity = [features.index(c) for c in ("iculos", "feat_age", "feat_hosp_adm_time")]
    fit_and_score(
        "rows at random", balanced & ~by_row, {"balanced rows": balanced & by_row}, everything
    )
    fit_and_score("rows at random, only age, admission time and ICU hour", balanced & ~by_row,
                  {"balanced rows": balanced & by_row}, identity)  # fmt: skip
    honest = {"balanced rows": balanced & by_patient, "all hours": by_patient}
    fit_and_score("patients", balanced & ~by_patient, honest, everything)
    table = pl.DataFrame(out).rename({"estimate": "auroc"})
    return save_table(r, table, "validation_recipe")
