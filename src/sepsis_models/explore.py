"""Try targets, weights and features. Five-fold cross-validation on TRAINING patients only.

    python -m sepsis_models.explore base utility_weight personal ...
    python -m sepsis_models.explore compare base personal ...

First 48 recorded hours. For each held-out fold, three folds are fitted and one stops the training,
so a held-out score never comes from a model that saw the patient. Thresholds of a fold come from
the held-out scores of the others.
"""

import json
import os
import sys
import time

import numpy as np
import polars as pl

from sepsis_models import metrics
from sepsis_models.flexible import HOURS, REG2, cv_utility
from sepsis_models.paths import MINING, RESULTS
from sepsis_models.run import LGBM, load, take

OUT = RESULTS / "explore"
THREADS = int(os.environ.get("OMP_NUM_THREADS", 4))

# name: (feature blocks, target, weight)
RECIPES = {
    "base": ("engineered", "label", None),
    "utility_weight": ("engineered", "gain", "gain"),
    "utility_weight_sqrt": ("engineered", "gain", "sqrt"),
    "early_target": ("engineered", "gain", None),
    "personal": ("engineered personal", "label", None),
    "site": ("engineered site", "label", None),
    "personal_weight": ("engineered personal", "gain", "gain"),
    "personal_weight_sqrt": ("engineered personal", "gain", "sqrt"),
    "personal_site": ("engineered personal site", "label", None),
}


def rows_of(split="train"):
    labels, names, X = load()
    keep = ((labels["split"] == split) & (labels["row"] < HOURS)).to_numpy()
    return labels.filter(keep), np.flatnonzero(keep), names, X


def design(blocks, labels, rows, names, X):
    parts, columns = [], []
    for block in blocks.split():
        if block == "engineered":
            parts.append(take(X, rows, list(range(len(names)))))
            columns += names
        elif block == "personal":
            P = np.load(MINING / "personal.npy", mmap_mode="r")
            extra = (MINING / "personal.txt").read_text(encoding="utf-8").split("\n")
            parts.append(take(P, rows, list(range(len(extra)))))
            columns += [f"{n}_personal" for n in extra]
        else:  # which hospital and unit: only useful at hospitals the model was trained at
            raw = pl.read_parquet(MINING / "raw.parquet", columns=["Unit1", "Unit2"])[rows]
            parts.append(
                np.column_stack(
                    [(labels["hospital"] == "A").to_numpy(), raw["Unit1"], raw["Unit2"]]
                ).astype(np.float32)
            )
            columns += ["feat_hospital_a", "feat_unit1", "feat_unit2"]
    return np.hstack(parts), columns


def target(labels, kind, weight):
    gain = labels["u_gain"].to_numpy()
    y = labels["label"].to_numpy() if kind == "label" else gain > 0
    w = None
    if weight:  # what a right or wrong alarm in this hour is worth in the challenge score
        w = np.abs(gain) if weight == "gain" else np.sqrt(np.abs(gain))
        w = (w / w.mean()).astype(np.float32)
    return y.astype(np.float32), w


def fit_predict(Z, y, w, fit, stop, held, params, rounds=2000):
    import lightgbm as lgb

    p = LGBM | {"objective": "binary", "metric": "auc", "seed": 0} | params
    p["num_threads"] = THREADS
    pick = lambda m: None if w is None else w[m]  # noqa: E731
    use = fit & (w > 0) if w is not None else fit
    data = lgb.Dataset(Z[use], y[use], weight=pick(use), params=p)
    check = lgb.Dataset(Z[stop], y[stop], weight=pick(stop), reference=data)
    calls = [lgb.early_stopping(50, verbose=False)]
    model = lgb.train(p, data, rounds, valid_sets=[check], callbacks=calls)
    return model.predict(Z[held]), model.best_iteration


def held_out(Z, y, w, fold, params):
    score, rounds = np.empty(len(y)), []
    for k in range(1, 6):
        stop = k % 5 + 1
        fit = (fold != k) & (fold != stop)
        score[fold == k], r = fit_predict(Z, y, w, fit, fold == stop, fold == k, params)
        rounds.append(r)
    return score, rounds


def boosted_other(kind, Z, y, fit, stop, held):
    if kind == "catboost":
        from catboost import CatBoostClassifier

        m = CatBoostClassifier(
            iterations=1500,
            learning_rate=0.08,
            depth=5,
            l2_leaf_reg=50,
            rsm=0.3,
            border_count=64,
            eval_metric="AUC",
            early_stopping_rounds=50,
            thread_count=THREADS,
            random_seed=0,
            verbose=False,
            allow_writing_files=False,
        ).fit(Z[fit], y[fit], eval_set=(Z[stop], y[stop]))
        return m.predict_proba(Z[held])[:, 1]
    import xgboost as xgb

    p = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "eta": 0.05,
        "max_depth": 4,
        "min_child_weight": 100,
        "lambda": 100,
        "colsample_bynode": 0.2,
        "subsample": 0.7,
        "tree_method": "hist",
        "max_bin": 127,
        "nthread": THREADS,
    }
    data = xgb.QuantileDMatrix(Z[fit], y[fit], max_bin=127)
    m = xgb.train(p, data, 1500, evals=[(xgb.DMatrix(Z[stop], y[stop]), "stop")],
                  early_stopping_rounds=50, verbose_eval=False)  # fmt: skip
    return m.predict(xgb.DMatrix(Z[held]), iteration_range=(0, m.best_iteration + 1))


def held_out_other(kind, Z, y, codes, fold):
    """The same folds with other kinds of model."""
    score = np.empty(len(y))
    for k in range(1, 6):
        stop = k % 5 + 1
        fit, check, held = (fold != k) & (fold != stop), fold == stop, fold == k
        if kind in ("catboost", "xgboost"):
            score[held] = boosted_other(kind, Z, y, fit, check, held)
        else:
            import torch

            from sepsis_models import gru

            make = {"gru": gru.Net, "convolutions": gru.Convolutions, "attention": gru.Attention}
            lo, hi = np.nanpercentile(Z[fit][::10], [1, 99], axis=0)
            ref = np.clip(Z[fit][::3], lo, hi)
            mean, sd = np.nanmean(ref, 0), np.nanstd(ref, 0) + 1e-6

            def scale(V, lo=lo, hi=hi, mean=mean, sd=sd):
                return np.nan_to_num((np.clip(V, lo, hi) - mean) / sd).astype(np.float32)

            net = gru.fit(
                scale(Z[fit]),
                y[fit],
                codes[fit],
                scale(Z[check]),
                y[check],
                codes[check],
                lambda t, s: metrics.ranking(t, s)[0],
                make=make[kind],
                log=lambda *a, **b: None,
            )
            torch.set_num_threads(THREADS)
            score[held] = gru.predict(net, scale(Z[held]), codes[held])
    return score


def learning_curve(Z, y, fold, codes, labels):
    """Does the score still rise with more patients?"""
    order = np.random.default_rng(0).permutation(codes[-1] + 1)[codes]
    share = order / (codes[-1] + 1)
    for part in (0.1, 0.25, 0.5, 1.0):
        score = np.empty(len(y))
        for k in range(1, 6):
            stop = k % 5 + 1
            fit = (fold != k) & (fold != stop) & (share < part)
            small = {"min_data_in_leaf": max(200, int(2000 * part))}
            score[fold == k], _ = fit_predict(
                Z, y, None, fit, fold == stop, fold == k, REG2 | small
            )
        np.save(OUT / f"patients_{part}.npy", score.astype(np.float32))
        show(f"{part:.0%} of patients", summary(score, labels, fold)[0])


def caught_and_bothered(alarm, labels):
    """Septic patients alarmed before clinical onset; non-septic patients ever alarmed."""
    a = metrics.alarms(alarm, labels)
    return a["septic_alarmed_before_onset"], a["nonseptic_patients_alarmed"]


def bothered_at(score, labels, caught=0.7):
    """Share of non-septic patients alarmed when the threshold catches 70% of septic ones."""
    p = (
        labels.select("patient_id", "septic", "hours_to_label")
        .with_columns(pl.Series("s", score))
        .filter(~pl.col("septic") | (pl.col("hours_to_label") > -6))
        .group_by("patient_id")
        .agg(pl.col("septic").first(), pl.col("s").max())
    )
    septic = p.filter("septic")["s"].to_numpy()
    return float((p.filter(~pl.col("septic"))["s"] >= np.quantile(septic, 1 - caught)).mean())


def summary(score, labels, fold):
    u, alarm = cv_utility(score, fold, labels)
    auroc, auprc = metrics.ranking(labels["label"].to_numpy(), score)
    c, b = caught_and_bothered(alarm, labels)
    return {
        "utility": u,
        "auroc": auroc,
        "auprc": auprc,
        "caught": c,
        "nonseptic_alarmed": b,
        "nonseptic_alarmed_at_70": bothered_at(score, labels),
    }, alarm


def boot_utilities(alarms, labels, n=1000, seed=0):
    codes = labels["patient_id"].rle_id().to_numpy()
    m = codes[-1] + 1
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(n)])
    out = {}
    for name, alarm in alarms.items():
        per = [np.bincount(codes, x, m) for x in metrics.utility_parts(alarm, labels)]
        o, i, best = (counts @ x for x in per)
        out[name] = (o - i) / (best - i)
    return out


def show(name, r, extra=""):
    print(
        f"{name:34s} U {r['utility']:.4f} AUROC {r['auroc']:.4f} AP {r['auprc']:.4f} "
        f"caught {r['caught']:.3f} non-septic alarmed {r['nonseptic_alarmed']:.3f} "
        f"(at 70% caught {r['nonseptic_alarmed_at_70']:.3f}) {extra}",
        flush=True,
    )


def compare(names):
    """Paired patient bootstrap against the first name."""
    labels, *_ = rows_of()
    fold = labels["cv_fold"].to_numpy()
    done = {n: summary(np.load(OUT / f"{n}.npy"), labels, fold) for n in names}
    boot = boot_utilities({n: a for n, (_, a) in done.items()}, labels)
    out = {}
    for n, (r, _) in done.items():
        d = np.percentile(boot[n] - boot[names[0]], [2.5, 97.5])
        out[n] = r | {"difference_ci": d.tolist()}
        show(n, r, f"diff {r['utility'] - done[names[0]][0]['utility']:+.4f} {d.round(4)}")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "compare":
        out = compare(sys.argv[2:])
        (OUT / f"compare_{sys.argv[2]}.json").write_text(json.dumps(out, indent=1))
        return
    labels, rows, names, X = rows_of()
    fold = labels["cv_fold"].to_numpy()
    cache = (None, None)
    codes = labels["patient_id"].rle_id().to_numpy()
    for name in sys.argv[1:]:
        start = time.time()
        if name not in RECIPES:  # all of these use every feature block
            Z = design("engineered personal site", labels, rows, names, X)[0]
            y, _ = target(labels, "label", None)
            if name == "learning_curve":
                learning_curve(Z, y, fold, codes, labels)
                continue
            score = held_out_other(name, Z, y, codes, fold)
            np.save(OUT / f"{name}.npy", score.astype(np.float32))
            show(name, summary(score, labels, fold)[0], f"{time.time() - start:.0f}s")
            continue
        blocks, kind, weight = RECIPES[name]
        if cache[0] != blocks:
            cache = (blocks, design(blocks, labels, rows, names, X)[0])
        y, w = target(labels, kind, weight)
        score, rounds = held_out(cache[1], y, w, fold, REG2)
        np.save(OUT / f"{name}.npy", score.astype(np.float32))
        show(name, summary(score, labels, fold)[0], f"trees {rounds} {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
