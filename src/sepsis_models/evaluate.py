"""Final evaluation on the test patients: run once, after all choices were made on validation.

    python -m sepsis_models.evaluate

The finalists and the ensemble recipe below were fixed from validation results only.
"""

import json

import numpy as np
import polars as pl

from sepsis_models import metrics
from sepsis_models.paths import MINING, RESULTS

FINALISTS = {
    "SIRS / qSOFA rule": "sirs_all_AB_s0",
    "ICU time only": "time_only_all_AB_s0",
    "Logistic, 6 h window": "logit_window_all_AB_s0",
    "Hazard, logit link": "hazard_logit_all_AB_s0",
    "Hazard, cloglog link": "hazard_cloglog_all_AB_s0",
    "Random forest, 6 h window": "rf_window_all_AB_s0",
    "XGBoost, 6 h window": "xgb_window_all_AB_s0",
    "LightGBM, 6 h window": "lgbm_window_all_AB_s0_reg2",
    "LightGBM, challenge label": "lgbm_label_all_AB_s0_reg2",
    "LightGBM, utility regression": "lgbm_utility_all_AB_s0_reg2",
    "GRU, challenge label": "gru_label_engineered_AB_s0_pooled",
}
# Four different ideas, equal weights, each mapped to its validation percentile first.
ENSEMBLE = [
    "Hazard, logit link",
    "LightGBM, challenge label",
    "LightGBM, utility regression",
    "GRU, challenge label",
]
REFERENCE = "LightGBM, challenge label"
EARLY_HOURS = 48
PROBABILITY_TARGET = {
    "Logistic, 6 h window": "y_window",
    "Hazard, logit link": "y_hazard",
    "LightGBM, 6 h window": "y_window",
    "LightGBM, challenge label": "label",
}
CROSS = {
    "ICU time only": "time_only_all_{}_s0",
    "Hazard, all": "hazard_logit_all_{}_s0",
    "Hazard, physiology": "hazard_logit_physiology_time_{}_s0",
    "LightGBM, all": "lgbm_label_all_{}_s0_reg2",
    "LightGBM, physiology": "lgbm_label_physiology_time_{}_s0_reg2",
    "LightGBM, measurement habits": "lgbm_label_process_time_{}_s0_reg2",
}


def read(run_id, labels):
    p = pl.read_parquet(RESULTS / "predictions" / f"{run_id}.parquet")
    record = json.loads((RESULTS / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))
    if not (p["patient_id"].equals(labels["patient_id"]) and p["row"].equals(labels["row"])):
        raise ValueError(f"{run_id}: predictions do not cover every validation and test hour")
    return p["score"].to_numpy(), record


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def main() -> None:
    labels = pl.read_parquet(MINING / "labels.parquet").filter(pl.col("split") != "train")
    part = {s: (labels["split"] == s).to_numpy() for s in ("validation", "test")}
    va, te = labels.filter(part["validation"]), labels.filter(part["test"])
    val, test, thr, gap = {}, {}, {}, {}
    for name, run_id in FINALISTS.items():
        s, rec = read(run_id, labels)
        val[name], test[name], thr[name] = s[part["validation"]], s[part["test"]], rec["threshold"]
        gap[name] = {k: rec["fit"][k] for k in ("auroc", "utility")}
    pct = {m: np.sort(val[m]) for m in ENSEMBLE}
    blend = lambda d: np.mean(  # noqa: E731
        [np.searchsorted(pct[m], d[m], "right") / len(pct[m]) for m in ENSEMBLE], axis=0
    )
    val["Ensemble"], test["Ensemble"] = blend(val), blend(test)
    thr["Ensemble"] = metrics.best_threshold(val["Ensemble"], va)

    boot = metrics.bootstrap(test, thr, te)
    models = {}
    for m in test:
        models[m] = {
            "threshold": thr[m],
            "fit": gap.get(m),
            "validation": metrics.evaluate(val[m], va, thr[m]),
            "test": metrics.evaluate(test[m], te, thr[m]),
            "ci": {k: interval(v) for k, v in boot[m].items()},
            "diff_vs_reference": {k: interval(boot[m][k] - boot[REFERENCE][k]) for k in boot[m]},
        }
    # Non-septic records almost never exceed 60 hours, so late hours reveal the outcome.
    # Same scores and thresholds, counted on the first 48 recorded hours only.
    early = (te["row"] < EARLY_HOURS).to_numpy()
    early_labels = te.filter(early)
    early_scores = {m: s[early] for m, s in test.items()}
    early_boot = metrics.bootstrap(early_scores, thr, early_labels)
    for m, s in early_scores.items():
        e = metrics.evaluate(s, early_labels, thr[m])
        keep = ("utility", "auroc", "auprc", "onset6h_auroc", "nonseptic_patients_alarmed")
        models[m]["test_first_48h"] = {k: e[k] for k in keep} | {
            "ci": {k: interval(v) for k, v in early_boot[m].items()}
        }
    calib = {}
    for m, target in PROBABILITY_TARGET.items():
        y = te[target].cast(pl.Float64).to_numpy()
        ok = ~np.isnan(y)
        calib[m] = {"target": target, **metrics.calibration(y[ok], test[m][ok].astype(float), 20)}

    cross = {}
    for name, pattern in CROSS.items():
        for home in "AB":
            s, rec = read(pattern.format(home), labels)
            for site in "AB":
                here = (labels["hospital"] == site).to_numpy()
                t, v = here & part["test"], here & part["validation"]
                tl = labels.filter(t)
                b = metrics.bootstrap({"m": s[t]}, {"m": rec["threshold"]}, tl, n=200)["m"]
                retuned = metrics.best_threshold(s[v], labels.filter(v))
                e = metrics.evaluate(s[t], tl, rec["threshold"])
                cross[f"{name} | {home}->{site}"] = {
                    "auroc": e["auroc"],
                    "auroc_ci": interval(b["auroc"]),
                    "utility": e["utility"],
                    "utility_ci": interval(b["utility"]),
                    "utility_threshold_retuned_at_site": metrics.utility(s[t] >= retuned, tl),
                }
    out = {
        "test_patients": te["patient_id"].n_unique(),
        "test_rows": te.height,
        "models": models,
        "calibration": calib,
        "cross_hospital": cross,
    }
    (RESULTS / "final.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    for m, r in models.items():
        t, v, c = r["test"], r["validation"], r["ci"]
        print(
            f"{m:30s} AUROC val {v['auroc']:.3f} test {t['auroc']:.3f} "
            f"[{c['auroc'][0]:.3f}, {c['auroc'][1]:.3f}] | "
            f"utility val {v['utility']:.3f} test {t['utility']:.3f} "
            f"[{c['utility'][0]:.3f}, {c['utility'][1]:.3f}] | first 48 h: "
            f"AUROC {r['test_first_48h']['auroc']:.3f} utility {r['test_first_48h']['utility']:.3f}"
        )
    for k, c in cross.items():
        print(f"{k:42s} AUROC {c['auroc']:.3f} utility {c['utility']:.3f}")


if __name__ == "__main__":
    main()
