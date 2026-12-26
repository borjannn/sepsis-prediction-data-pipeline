"""Train one model and save its hourly predictions plus a traceable run record.

    python -m sepsis_models.run --model lgbm_window --features all --train-on AB

Protocol (nothing here ever scores the test patients; sepsis_models.evaluate does, at the end):
    fit         training patients, CV folds 1-4
    early stop  training patients, CV fold 5
    threshold   validation patients (same hospitals as the training data)
Predictions are written for every hour of every patient outside `fit`, and for a fixed
sample of `fit` patients so the train/validation gap (overfitting) can be measured.
"""

import argparse
import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl

from sepsis_models import metrics
from sepsis_models.features import feature_sets
from sepsis_models.linear import (
    CORE,
    EARLY_TIME_GROUPS,
    TIME_GROUPS,
    Design,
    fit_glm,
    inverse_link,
)
from sepsis_models.paths import MINING, RESULTS, ROOT

THREADS = 4
TARGET = {
    "sirs": None,
    "time_only": "y_window",
    "logit_window": "y_window",
    "hazard_logit": "y_hazard",
    "hazard_cloglog": "y_hazard",
    "lgbm_window": "y_window",
    "lgbm_hazard": "y_hazard",
    "lgbm_label": "label",
    "lgbm_utility": "u_gain",
    "rf_window": "y_window",
    "xgb_window": "y_window",
    "gru_window": "y_window",
    "gru_label": "label",
    "lstm_label": "label",
}
# Deliberately conservative trees: big leaves, strong L2, half the columns per tree.
LGBM = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 500,
    "lambda_l2": 10.0,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "max_bin": 127,
    "num_threads": THREADS,
    "verbosity": -1,
}


def load():
    labels = pl.read_parquet(MINING / "labels.parquet").with_columns(
        (pl.col("u_pos") - pl.col("u_neg")).alias("u_gain")
    )
    names = (MINING / "features.txt").read_text(encoding="utf-8").split("\n")
    return labels, names, np.load(MINING / "features.npy", mmap_mode="r")


def take(X, rows, cols, chunk=200_000):
    """Copy selected rows and columns of the memory-mapped matrix without loading all of it."""
    out = np.empty((len(rows), len(cols)), np.float32)
    for i in range(0, len(rows), chunk):
        r = rows[i : i + chunk]
        lo, hi = r[0], r[-1] + 1
        out[i : i + len(r)] = np.asarray(X[lo:hi])[r - lo][:, cols]
    return out


def raw_inputs(Z, n_vars):
    """Undo the carrying forward: a value is shown only in the hour it was measured.

    Columns of Z: n_vars latest values, n_vars hours since measurement, others, n_vars measured
    flags, ICU hour. Hours since measurement go to a log scale; never measured counts as the
    longest stay in the data (336 h), not as missing.
    """
    flags = Z[:, -1 - n_vars : -1]
    Z[:, :n_vars][flags == 0] = np.nan
    since = Z[:, n_vars : 2 * n_vars]
    Z[:, n_vars : 2 * n_vars] = np.log1p(np.nan_to_num(since, nan=336.0))
    return Z


def train_boosted(model, X, y, Xt, yt, names, seed, params):
    if model == "xgb_window":
        import xgboost as xgb

        b = xgb.train(
            {
                "objective": "binary:logistic",
                "eval_metric": "auc",
                "eta": 0.05,
                "max_depth": 6,
                "min_child_weight": 50,
                "lambda": 10,
                "colsample_bytree": 0.5,
                "subsample": 0.8,
                "tree_method": "hist",
                "max_bin": 127,
                "nthread": THREADS,
                "seed": seed,
            },
            xgb.QuantileDMatrix(X, y, max_bin=127),
            1000,
            evals=[(xgb.DMatrix(Xt, yt), "tune")],
            early_stopping_rounds=50,
            verbose_eval=False,
        )
        info = {"rounds": b.best_iteration + 1}
        return lambda Z: b.predict(xgb.DMatrix(Z), iteration_range=(0, b.best_iteration + 1)), info
    import lightgbm as lgb

    p = LGBM | {"seed": seed} | params
    p |= (
        {"objective": "l2", "metric": "l2"}
        if model == "lgbm_utility"
        else {"objective": "binary", "metric": "auc"}
    )
    rounds, calls = 1000, [lgb.early_stopping(50, verbose=False)]
    if model == "rf_window":
        p |= {
            "boosting": "rf",
            "num_leaves": 255,
            "min_data_in_leaf": 200,
            "lambda_l2": 0.0,
            "feature_fraction": 1.0,
            "feature_fraction_bynode": 0.1,
            "bagging_fraction": 0.5,
        }
        rounds, calls = 200, []
    data = lgb.Dataset(X, y, feature_name=names, params=p)
    b = lgb.train(
        p, data, rounds, valid_sets=[lgb.Dataset(Xt, yt, reference=data)], callbacks=calls
    )
    gain = b.feature_importance("gain")
    top = np.argsort(-gain)[:30]
    info = {
        "rounds": b.best_iteration or rounds,
        "importance": {names[i]: float(gain[i] / gain.sum()) for i in top},
    }
    return b.predict, info


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def run(
    model: str,
    features: str = "all",
    train_on: str = "AB",
    seed: int = 0,
    tag: str = "",
    params: dict | None = None,
    max_hours: int | None = None,
) -> str:
    started = time.time()
    labels, names, X = load()
    cols = {n: i for i, n in enumerate(names)}
    target = TARGET[model]
    # With max_hours, later hours are used for nothing: not fitting, early stopping, or threshold.
    in_scope = pl.col("row") < max_hours if max_hours else pl.lit(True)
    home = pl.col("hospital").is_in(list(train_on))
    flags = labels.select(
        (home & (pl.col("split") == "train") & (pl.col("cv_fold") != 5))
        .fill_null(False)
        .alias("fit"),
        (home & (pl.col("split") == "train") & (pl.col("cv_fold") == 5))
        .fill_null(False)
        .alias("tune"),
    )
    scope = labels.select(in_scope.alias("s").cast(pl.Boolean))["s"].to_numpy()
    fit_patient = flags["fit"].to_numpy()
    fit_mask, tune_mask = fit_patient & scope, flags["tune"].to_numpy() & scope
    codes = labels["patient_id"].rle_id().to_numpy()
    # every 5th fit patient is also predicted, to measure the train/validation gap
    predict_rows = np.flatnonzero(~fit_patient | (codes % 5 == 0))
    info: dict = {}

    if target:
        y_all = labels[target].cast(pl.Float32).to_numpy()  # null -> NaN = not in the risk set
        usable = ~np.isnan(y_all)
        fit_rows, tune_rows = np.flatnonzero(fit_mask & usable), np.flatnonzero(tune_mask & usable)

    if model == "sirs":
        use = [cols["feat_sirs_count"], cols["feat_qsofa_partial"]]
        predictor = lambda Z: Z[:, 0] + Z[:, 1] / 10  # noqa: E731
    elif model in ("time_only", "logit_window", "hazard_logit", "hazard_cloglog"):
        core = [] if model == "time_only" else CORE
        process = []
        if features == "all" and core:
            process = [f"{v}_hours_since" for v in ("lactate", "wbc", "creatinine", "temp")]
            process += ["lab_draw_hours_24h", "n_labs_measured"]
        design = Design(core, process, groups=EARLY_TIME_GROUPS if max_hours else TIME_GROUPS)
        wanted = ["iculos", *core, *process]
        use = [cols[f"feat_{n}"] for n in wanted]
        local = {f"feat_{n}": i for i, n in enumerate(wanted)}
        link = "cloglog" if model == "hazard_cloglog" else "logit"
        Z = take(X, fit_rows, use)
        if core:
            design.fit(Z, local)
        else:
            design.stats = np.zeros((5, 0))
        cluster = (
            np.unique(codes[fit_rows], return_inverse=True)[1] if target == "y_window" else None
        )
        beta, se = fit_glm(design(Z, local), y_all[fit_rows].astype(float), link, cluster=cluster)
        info["coefficients"] = [
            {"term": t, "beta": b, "se": s, "odds_ratio": float(np.exp(b))}
            for t, b, s in zip(design.terms, beta.tolist(), se.tolist(), strict=True)
        ]
        predictor = lambda Z: inverse_link(design(Z, local) @ beta, link)  # noqa: E731
    elif model.startswith(("gru", "lstm")):
        from sepsis_models import gru

        wanted = [
            n
            for n in names
            if n.endswith("_last") or n in ("feat_age", "feat_gender", "feat_hosp_adm_time")
        ]
        if features == "engineered":  # same inputs as the trees
            wanted = [n for n in names if n != "feat_iculos"]
        elif features == "all":
            wanted += [n for n in names if n.endswith("_hours_since")]
        elif features == "raw":  # see raw_inputs; no rolling windows, scores or trends
            measured = [n for n in names if n.endswith("_measured") and not n.startswith("feat_n_")]
            stems = [n.removesuffix("_measured") for n in measured]
            wanted = [f"{s}_last" for s in stems] + [f"{s}_hours_since" for s in stems]
            wanted += ["feat_age", "feat_gender", "feat_hosp_adm_time"]
        n_values = len(wanted)
        if features == "raw":
            wanted += measured
        elif features == "all":
            wanted += [n for n in names if n.endswith("_measured") and not n.startswith("feat_n_")]
        wanted += ["feat_iculos"]
        use = [cols[n] for n in wanted]
        fit_rows, tune_rows = np.flatnonzero(fit_mask), np.flatnonzero(tune_mask)  # whole stays

        def inputs(rows):
            Z = take(X, rows, use)
            return raw_inputs(Z, len(measured)) if features == "raw" else Z

        Z = inputs(fit_rows)
        lo, hi = np.nanpercentile(Z[::10, :n_values], [1, 99], axis=0)
        mean = np.nanmean(np.clip(Z[:, :n_values], lo, hi), 0)
        sd = np.nanstd(np.clip(Z[:, :n_values], lo, hi), 0) + 1e-6

        def scale(Z):
            Z[:, :n_values] = np.nan_to_num((np.clip(Z[:, :n_values], lo, hi) - mean) / sd)
            Z[:, -1] = np.log1p(Z[:, -1]) / 3
            return Z

        def auc(y, s):
            ok = ~np.isnan(y)
            return metrics.ranking(y[ok], s[ok])[0]

        net = gru.fit(
            scale(Z),
            y_all[fit_rows],
            codes[fit_rows],
            scale(inputs(tune_rows)),
            y_all[tune_rows],
            codes[tune_rows],
            auc,
            seed=seed,
            make=gru.LSTM if model.startswith("lstm") else gru.Net,
            # on raw hours the LSTM was still improving at 15 epochs; the GRU always stopped earlier
            epochs=40 if model.startswith("lstm") else 15,
        )
        predictor = None
    else:
        chosen = feature_sets(names)[features]
        use = [cols[n] for n in chosen]
        predictor, info = train_boosted(
            model,
            take(X, fit_rows, use),
            y_all[fit_rows],
            take(X, tune_rows, use),
            y_all[tune_rows],
            chosen,
            seed,
            params or {},
        )
    # Predict in blocks (whole stays for the GRU and LSTM), so memory stays bounded.
    score = np.empty(len(predict_rows), np.float32)
    if model.startswith(("gru", "lstm")):
        cuts = np.searchsorted(codes[predict_rows], np.arange(0, codes[-1] + 5000, 5000))
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            r = predict_rows[a:b]
            score[a:b] = gru.predict(net, scale(inputs(r)), codes[r])
    else:
        for a in range(0, len(predict_rows), 200_000):
            r = predict_rows[a : a + 200_000]
            score[a : a + len(r)] = predictor(take(X, r, use))

    sub = labels[predict_rows].with_columns(
        pl.Series("score", score), pl.Series("fit", fit_mask[predict_rows])
    )
    valid = sub.filter(home & in_scope & (pl.col("split") == "validation"))
    threshold = metrics.best_threshold(valid["score"].to_numpy(), valid)
    fitted = sub.filter(pl.col("fit") & in_scope)
    config = {
        "model": model,
        "features": features,
        "train_on": train_on,
        "seed": seed,
        "target": target,
        "params": params or {},
        "tag": tag,
        "max_hours": max_hours,
    }
    run_id = "_".join(
        x for x in (model, features, train_on, f"s{seed}", tag, max_hours and f"h{max_hours}") if x
    )
    record = {
        "run_id": run_id,
        **config,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "src")),
        "data_sha256": hashlib.sha256((MINING / "labels.parquet").read_bytes()).hexdigest()[:16],
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "seconds": round(time.time() - started, 1),
        "threshold": threshold,
        "fit": metrics.evaluate(fitted["score"].to_numpy(), fitted, threshold),
        "validation": metrics.evaluate(valid["score"].to_numpy(), valid, threshold),
        "info": info,
    }
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    (
        sub.filter(pl.col("split").is_in(["validation", "test"]))
        .select("patient_id", "row", "hospital", "split", "score")
        .with_columns((pl.col("score") >= threshold).alias("alarm"))
        .write_parquet(RESULTS / "predictions" / f"{run_id}.parquet")
    )
    (RESULTS / "runs" / f"{run_id}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    v, f = record["validation"], record["fit"]
    print(
        f"{run_id:42s} {record['seconds']:6.0f}s  val U {v['utility']:.3f} AUROC {v['auroc']:.3f} "
        f"onset6h {v['onset6h_auroc']:.3f} | fit U {f['utility']:.3f} AUROC {f['auroc']:.3f}",
        flush=True,
    )
    return run_id


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--model", nargs="+", choices=TARGET, required=True)
    a.add_argument("--features", nargs="+", default=["all"])
    a.add_argument("--train-on", nargs="+", default=["AB"], choices=["AB", "A", "B"])
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--params", type=json.loads, default={}, help="LightGBM overrides, as JSON")
    a.add_argument("--tag", default="", help="suffix for the run id, needed with --params")
    a.add_argument("--max-hours", type=int, help="use only the first N recorded hours")
    a = a.parse_args()
    for t in a.train_on:
        for f in a.features:
            for m in a.model:
                run(m, f, t, a.seed, a.tag, a.params, a.max_hours)


if __name__ == "__main__":
    main()
