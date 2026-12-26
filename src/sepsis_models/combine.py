"""Combine different models, then check the winners once on validation patients.

    python -m sepsis_models.combine cv         # held-out scores of training patients
    python -m sepsis_models.combine bag base   # fit one kind five times and score validation
    python -m sepsis_models.combine confirm    # compare on validation, after the choices are fixed

A combination is the plain average of log-odds. No weights are fitted. For validation, each kind of
model is fitted five times, each time with another training fold used for early stopping, and the
five are averaged. Thresholds come from the held-out scores of training patients, so validation
patients influence nothing.
"""

import json
import sys

import numpy as np

from sepsis_models import metrics
from sepsis_models.alarm_rules import logit
from sepsis_models.explore import (
    OUT,
    boosted_other,
    boot_utilities,
    bothered_at,
    design,
    fit_predict,
    rows_of,
    show,
    summary,
    target,
)
from sepsis_models.flexible import REG2

COMBINATIONS = {
    "LightGBM + XGBoost": ("personal_site", "xgboost"),
    "LightGBM + CatBoost": ("personal_site", "catboost"),
    "three tree models": ("personal_site", "xgboost", "catboost"),
    "three tree models + GRU": ("personal_site", "xgboost", "catboost", "gru"),
}


def average(scores):
    return np.mean([logit(s.astype(float)) for s in scores], axis=0)


def cv(extra=()):
    labels, *_ = rows_of()
    fold = labels["cv_fold"].to_numpy()
    read = lambda n: np.load(OUT / f"{n}.npy")  # noqa: E731
    scores = {n: read(n) for n in ("base", "personal_site", "xgboost", "catboost", "gru")}
    combos = dict(COMBINATIONS)
    for n in extra:
        scores[n] = read(n)
        combos[f"{n} + XGBoost + CatBoost"] = (n, "xgboost", "catboost")
        combos[f"{n} + XGBoost + CatBoost + GRU"] = (n, "xgboost", "catboost", "gru")
    scores |= {c: average([scores[m] for m in members]) for c, members in combos.items()}
    done = {n: summary(s, labels, fold) for n, s in scores.items()}
    boot = boot_utilities({n: a for n, (_, a) in done.items()}, labels)
    out = {}
    for n, (r, _) in done.items():
        ci = np.percentile(boot[n] - boot["base"], [2.5, 97.5])
        out[n] = r | {"difference_ci": ci.tolist()}
        show(n, r, f"diff {r['utility'] - done['base'][0]['utility']:+.4f} {ci.round(4)}")
    (OUT / "combine_cv.json").write_text(json.dumps(out, indent=1))


def tuned_settings():
    import optuna

    from sepsis_models.tune import FIXED, STUDY

    s = optuna.load_study(study_name=STUDY, storage=f"sqlite:///{OUT / 'tuning.db'}")
    return FIXED | {"bagging_freq": 1} | s.best_params, s.best_trial


def bag(kind):
    """Five fits on training patients, averaged, for the validation patients."""
    tl, tr, names, X = rows_of("train")
    vl, vr, *_ = rows_of("validation")
    blocks = "engineered" if kind == "base" else "engineered personal site"
    Z = np.vstack([design(blocks, a, b, names, X)[0] for a, b in ((tl, tr), (vl, vr))])
    fold = np.r_[tl["cv_fold"].to_numpy(), np.zeros(len(vl), int)]
    y = np.r_[target(tl, "label", None)[0], np.zeros(len(vl), np.float32)]  # never used
    params = tuned_settings()[0] if kind == "tuned" else REG2
    parts = []
    for stop in range(1, 6):
        fit = (fold > 0) & (fold != stop)
        if kind in ("xgboost", "catboost"):
            parts.append(boosted_other(kind, Z, y, fit, fold == stop, fold == 0))
        else:
            parts.append(fit_predict(Z, y, None, fit, fold == stop, fold == 0, params)[0])
    np.save(OUT / f"validation_{kind}.npy", average(parts).astype(np.float32))
    np.save(OUT / f"validation_{kind}_single.npy", logit(parts[4]).astype(np.float32))


def confirm():
    """Fixed before looking: the main candidate is tuned LightGBM + XGBoost + CatBoost, against
    the earlier settings (one LightGBM). The rows in between only show where a gain comes from.
    """
    trial = tuned_settings()[1].number
    held = {"base": "base", "personal_site": "personal_site", "tuned": f"trial_{trial}"}
    held |= {"xgboost": "xgboost", "catboost": "catboost"}
    tl, *_ = rows_of("train")
    vl, *_ = rows_of("validation")
    inside = {k: logit(np.load(OUT / f"{f}.npy").astype(float)) for k, f in held.items()}
    outside = {k: np.load(OUT / f"validation_{k}.npy").astype(float) for k in held}
    trees = ["tuned", "xgboost", "catboost"]
    for part in (inside, outside):
        part["tuned + XGBoost + CatBoost"] = np.mean([part[k] for k in trees], axis=0)
    inside["base, single fit"] = inside["base"]
    outside["base, single fit"] = np.load(OUT / "validation_base_single.npy").astype(float)
    order = ["base, single fit", "base", "personal_site", "tuned", "xgboost", "catboost"]
    order.append("tuned + XGBoost + CatBoost")
    thr = {k: metrics.best_threshold(inside[k], tl) for k in order}
    res = {k: metrics.evaluate(outside[k], vl, thr[k]) for k in order}
    boot = metrics.bootstrap({k: outside[k] for k in order}, thr, vl, n=1000)
    out = {}
    for k in order:
        d = {}
        for m in ("utility", "auroc"):
            ci = np.percentile(boot[k][m] - boot[order[0]][m], [2.5, 97.5])
            d[m] = [res[k][m] - res[order[0]][m], *ci.tolist()]
        at = bothered_at(outside[k], vl)
        out[k] = res[k] | {"difference": d, "nonseptic_alarmed_at_70": at}
        print(
            f"{k:28s} U {res[k]['utility']:.4f} {np.round(d['utility'], 4)} "
            f"AUROC {res[k]['auroc']:.4f} {np.round(d['auroc'], 4)} "
            f"caught {res[k]['septic_alarmed_before_onset']:.3f} non-septic alarmed "
            f"{res[k]['nonseptic_patients_alarmed']:.3f} (at 70% caught {at:.3f})"
        )
    (OUT / "confirm.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"cv": lambda: cv(sys.argv[2:]), "bag": lambda: bag(sys.argv[2]), "confirm": confirm}[
        sys.argv[1]
    ]()
