"""Test-set comparison on the first 48 recorded hours.

    python -m sepsis_models.early

Everything below was fixed from validation results, before the test patients were scored:
the settings (reg2 trees), the finalists, the ensemble recipe and the four comparisons.
"""

import json

import numpy as np
import polars as pl

from sepsis_models import metrics
from sepsis_models.evaluate import ENSEMBLE, FINALISTS, interval, read
from sepsis_models.paths import MINING, RESULTS

HOURS = 48
TRAINED_EARLY = {
    "SIRS / qSOFA rule": "sirs_all_AB_s0_h48",
    "ICU time only": "time_only_all_AB_s0_h48",
    "Logistic, 6 h window": "logit_window_all_AB_s0_h48",
    "Hazard, logit link": "hazard_logit_all_AB_s0_h48",
    "LightGBM, 6 h window": "lgbm_window_all_AB_s0_reg2_h48",
    "LightGBM, utility regression": "lgbm_utility_all_AB_s0_reg2_h48",
    "LightGBM, challenge label": "lgbm_label_all_AB_s0_reg2_h48",
    "LightGBM, challenge label, no ICU time": "lgbm_label_no_time_AB_s0_reg2_h48",
    "GRU, challenge label": "gru_label_engineered_AB_s0_pooled_h48",
}
BEST = "LightGBM, challenge label"
# (a, b): the paired difference a - b is reported
COMPARISONS = [
    (f"{BEST} | 48 h", f"{BEST} | all hours, retuned"),
    ("Hazard, logit link | 48 h", "Hazard, logit link | all hours, retuned"),
    (f"{BEST}, no ICU time | 48 h", f"{BEST} | 48 h"),
    (f"{BEST} | 48 h", "Hazard, logit link | 48 h"),
]
CROSS = {
    "Hazard": "hazard_logit_all_{}_s0_h48",
    "LightGBM": "lgbm_label_all_{}_s0_reg2_h48",
    "LightGBM, no ICU time": "lgbm_label_no_time_{}_s0_reg2_h48",
}


def main() -> None:
    labels = pl.read_parquet(MINING / "labels.parquet").filter(pl.col("split") != "train")
    early = (labels["row"] < HOURS).to_numpy()
    va = early & (labels["split"] == "validation").to_numpy()
    te = early & (labels["split"] == "test").to_numpy()
    val_labels, test_labels = labels.filter(va), labels.filter(te)
    val, test, thr = {}, {}, {}

    def add(name, score):
        val[name], test[name] = score[va], score[te]
        thr[name] = metrics.best_threshold(val[name], val_labels)

    for name, run_id in TRAINED_EARLY.items():
        add(f"{name} | 48 h", read(run_id, labels)[0])
    for name in ("Hazard, logit link", BEST):
        add(f"{name} | all hours, retuned", read(FINALISTS[name], labels)[0])
    members = [f"{m} | 48 h" for m in ENSEMBLE]
    ranks = {m: np.sort(val[m]) for m in members}
    for part in (val, test):
        part["Ensemble | 48 h"] = np.mean(
            [np.searchsorted(ranks[m], part[m], "right") / len(ranks[m]) for m in members], axis=0
        )
    thr["Ensemble | 48 h"] = metrics.best_threshold(val["Ensemble | 48 h"], val_labels)

    boot = metrics.bootstrap(test, thr, test_labels)
    models = {
        m: {
            "threshold": thr[m],
            "validation": metrics.evaluate(val[m], val_labels, thr[m]),
            "test": metrics.evaluate(test[m], test_labels, thr[m]),
            "ci": {k: interval(v) for k, v in boot[m].items()},
        }
        for m in test
    }
    comparisons = [
        {
            "a": a,
            "b": b,
            **{
                k: [models[a]["test"][k] - models[b]["test"][k], *interval(boot[a][k] - boot[b][k])]
                for k in ("utility", "auroc")
            },
        }
        for a, b in COMPARISONS
    ]
    cross = {}
    for name, pattern in CROSS.items():
        for home in "AB":
            score, record = read(pattern.format(home), labels)
            for site in "AB":
                here = te & (labels["hospital"] == site).to_numpy()
                e = metrics.evaluate(score[here], labels.filter(here), record["threshold"])
                cross[f"{name} | {home}->{site}"] = {k: e[k] for k in ("auroc", "utility")}

    out = {"hours": HOURS, "models": models, "comparisons": comparisons, "cross_hospital": cross}
    (RESULTS / "early.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for m, r in models.items():
        v, t, c = r["validation"], r["test"], r["ci"]
        print(
            f"{m:46s} val AUROC {v['auroc']:.3f} U {v['utility']:.3f} | test AUROC "
            f"{t['auroc']:.3f} [{c['auroc'][0]:.3f}, {c['auroc'][1]:.3f}] U {t['utility']:.3f} "
            f"[{c['utility'][0]:.3f}, {c['utility'][1]:.3f}]"
        )
    for c in comparisons:
        print(
            c["a"], "minus", c["b"], {k: np.round(c[k], 3).tolist() for k in ("utility", "auroc")}
        )
    for k, c in cross.items():
        print(f"{k:32s} AUROC {c['auroc']:.3f} utility {c['utility']:.3f}")


if __name__ == "__main__":
    main()
