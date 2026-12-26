"""Who is missed, who is alarmed for nothing, and can a smarter alarm rule help?

    python -m sepsis_models.alarm_rules personal_site

Uses the held-out scores written by explore.py (training patients). A rule only uses the current
and earlier scores of the patient. Rule and threshold of a fold are chosen on the other folds.
"""

import json
import sys

import numpy as np
import polars as pl

from sepsis_models import metrics
from sepsis_models.explore import OUT, boot_utilities, fit_predict, rows_of, show, summary


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def history(labels, score):
    """Causal summaries of each patient's own score so far, on the log-odds scale."""
    s, over = pl.col("s"), lambda e: e.over("patient_id")  # noqa: E731
    df = labels.select("patient_id", "row").with_columns(pl.Series("s", logit(score)))
    return df.select(
        s.alias("now"),
        over(s.rolling_min(2, min_samples=2)).fill_null(-20).alias("two high hours in a row"),
        over(s.rolling_min(3, min_samples=3)).fill_null(-20).alias("three high hours in a row"),
        over(s.rolling_mean(3, min_samples=1)).alias("mean of 3 hours"),
        over(s.ewm_mean(alpha=0.5)).alias("smoothed, fast"),
        over(s.ewm_mean(alpha=0.25)).alias("smoothed, slow"),
        (s + 0.5 * (s - over(s.rolling_mean(6, min_samples=1)))).alias("react to a rise"),
        (0.5 * s + 0.5 * over(s.cum_max())).alias("half now, half highest so far"),
        over(s.cum_max()).alias("stay on after the first alarm"),
    )


def second_stage(labels, score, fold):
    """A small model that reads the path of the score instead of a fixed rule."""
    s, over = pl.col("s"), lambda e: e.over("patient_id")  # noqa: E731
    df = labels.select("patient_id", "row", "hospital").with_columns(pl.Series("s", logit(score)))
    Z = df.select(
        s,
        "row",
        (pl.col("hospital") == "A").cast(pl.Int8).alias("a"),
        *[(s - over(s.shift(k))).alias(f"d{k}") for k in (1, 3, 6, 12)],
        *[over(s.rolling_mean(k, min_samples=1)).alias(f"m{k}") for k in (3, 6, 12)],
        over(s.cum_max()).alias("top"),
        over(s.cum_min()).alias("low"),
        over(s.first()).alias("start"),
    )
    Z = Z.to_numpy().astype(np.float32)
    y = labels["label"].to_numpy().astype(np.float32)
    out = np.empty(len(y))
    small = {"num_leaves": 6, "min_data_in_leaf": 3000, "lambda_l2": 100, "feature_fraction": 0.7}
    for k in range(1, 6):
        stop = k % 5 + 1
        fit = (fold != k) & (fold != stop)
        out[fold == k], _ = fit_predict(Z, y, None, fit, fold == stop, fold == k, small)
    return out


def mistakes(alarm, labels, names, X, rows):
    use = [
        "iculos",
        "hosp_adm_time",
        "sirs_count",
        "sofa_partial",
        "temp_max_24h",
        "hr_mean_6h",
        "resp_mean_6h",
        "map_min_24h",
        "lab_draw_hours_24h",
    ]
    F = np.asarray(X[rows][:, [names.index(f"feat_{n}") for n in use]])
    df = labels.with_columns(
        pl.Series("alarm", alarm), *[pl.Series(n, F[:, j]) for j, n in enumerate(use)]
    )
    df = df.with_columns(
        (pl.col("alarm") & (pl.col("hours_to_label") > -6)).any().over("patient_id").alias("caught")
    )
    at = df.filter(pl.col("hours_to_label") == 0)  # the hour the label starts
    print("\nSeptic patients at the hour the label starts, caught or missed (medians)")
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, tbl_hide_dataframe_shape=True):
        print(at.group_by("caught").agg(pl.len(), *[pl.col(n).median().round(2) for n in use]))
        hour = pl.col("iculos").cut([1, 6, 12, 24, 36]).alias("label starts at ICU hour")
        for by in ("hospital", hour):
            print(at.group_by(by).agg(pl.len(), pl.col("caught").mean().round(3)).sort(pl.nth(0)))
        first = df.filter("alarm").group_by("patient_id", maintain_order=True).first()
        print("First alarm of non-septic and septic patients (medians)")
        print(first.group_by("septic").agg(pl.len(), *[pl.col(n).median().round(2) for n in use]))
        n = (
            df.filter(~pl.col("septic"))
            .group_by("patient_id", "hospital")
            .agg(pl.col("alarm").any(), pl.col("alarm").sum().alias("hours"))
        )
        print(n.group_by("hospital").agg(pl.len(), pl.col("alarm").mean().round(3),
              pl.col("hours").filter("alarm").median().alias("alarm hours")))  # fmt: skip


def main():
    name = sys.argv[1]
    labels, rows, names, X = rows_of()
    fold = labels["cv_fold"].to_numpy()
    score = np.load(OUT / f"{name}.npy").astype(float)
    H = history(labels, score)
    rules = {n: H[n].to_numpy() for n in H.columns}
    rules["second model on the score's path"] = second_stage(labels, score, fold)
    results, alarms = {}, {}
    for n, s in rules.items():
        results[n], alarms[n] = summary(s, labels, fold)
    # honest choice between the fixed rules: for each fold, the best rule on the other folds
    picked = np.zeros(len(score), bool)
    for k in range(1, 6):
        rest = fold != k
        sub = labels.filter(rest)
        best = max(
            H.columns,
            key=lambda n: metrics.utility(
                rules[n][rest] >= metrics.best_threshold(rules[n][rest], sub), sub
            ),
        )
        t = metrics.best_threshold(rules[best][rest], sub)
        picked[~rest] = rules[best][~rest] >= t
        print(f"fold {k}: {best}")
    alarms["rule chosen on other folds"] = picked
    boot = boot_utilities(alarms, labels)
    for n, r in results.items():
        r["difference_ci"] = np.percentile(boot[n] - boot["now"], [2.5, 97.5]).tolist()
        show(n, r, f"diff CI {np.round(r['difference_ci'], 4)}")
    u = metrics.utility(picked, labels)
    ci = np.percentile(boot["rule chosen on other folds"] - boot["now"], [2.5, 97.5])
    print(f"rule chosen on other folds: U {u:.4f}, diff CI {ci.round(4)}")
    results["rule chosen on other folds"] = {"utility": u, "difference_ci": ci.tolist()}
    (OUT / f"rules_{name}.json").write_text(json.dumps(results, indent=1))
    mistakes(alarms["now"], labels, names, X, rows)


if __name__ == "__main__":
    main()
