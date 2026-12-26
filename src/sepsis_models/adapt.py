"""How to use a model at a hospital it was not trained at. First 48 recorded hours.

    python -m sepsis_models.adapt dev A B      # from A to B, training patients only
    python -m sepsis_models.adapt final A B    # scored on B's test patients

Methods, each using N patients of the new hospital:
  as is            nothing is adapted
  alarm rate       new threshold with the same share of alarmed hours as at home (no outcomes)
  scale            features moved to the home mean and spread (no outcomes)
  scale+alarm rate both (no outcomes)
  threshold        new threshold from local outcomes
  scale+threshold  both
  extra trees      home model plus small correction trees fitted on local outcomes
  local only       a model trained on the N patients alone

Fixed before scoring the test patients: every method is reported, and the three questions are
whether (1) a new threshold, (2) rescaling without outcomes, (3) learning from local outcomes
repairs the loss. In cross-validation only (3) did.
"""

import json
import sys
import warnings

import numpy as np
import polars as pl

from sepsis_models import metrics
from sepsis_models.flexible import HOURS, REG2
from sepsis_models.linear import CORE, EARLY_TIME_GROUPS, Design, fit_glm
from sepsis_models.paths import RESULTS
from sepsis_models.run import LGBM, load, take

SMALL = {"num_leaves": 4, "min_data_in_leaf": 500, "lambda_l2": 100, "feature_fraction": 0.3}
ROUNDS = 100
SIZES = (250, 1000, 4000, None)  # None: all available


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def moments(Z):
    with warnings.catch_warnings():  # some features are empty in small samples
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(Z, 0), np.nanstd(Z, 0)


def rescale(Z, local, home, skip):
    """Move local features to the home mean and spread; binary ones and ICU time stay."""
    (m, s), (hm, hs) = local, home
    ok = (s > 1e-6) & (hs > 1e-6) & np.isfinite(s) & np.isfinite(hs) & ~skip
    out = Z.copy()
    out[:, ok] = (Z[:, ok] - m[ok]) / s[ok] * hs[ok] + hm[ok]
    return out


def main():
    import lightgbm as lgb

    phase, home, away = sys.argv[1:4]
    draws = 3  # random samples of local patients
    labels, names, X = load()
    early = labels["row"] < HOURS
    split, fold = labels["split"], labels["cv_fold"].fill_null(0)
    h, a = labels["hospital"] == home, labels["hospital"] == away
    train = split == "train"
    if phase == "dev":  # nothing but training patients
        sets = {
            "fit": h & train & fold.is_in([1, 2, 3]),
            "stop": h & train & (fold == 4),
            "home_threshold": h & train & (fold == 5),
            "pool": a & train & fold.is_in([1, 2, 3]),
            "score": a & train & fold.is_in([4, 5]),
        }
    else:
        sets = {
            "fit": h & train & (fold != 5),
            "stop": h & train & (fold == 5),
            "home_threshold": h & (split == "validation"),
            "pool": a & train,
            "score": a & (split == "test"),
        }
    L, Z = {}, {}
    for k, m in sets.items():
        rows = np.flatnonzero((m & early).to_numpy())
        L[k], Z[k] = labels[rows], take(X, rows, list(range(len(names))))
    y = {k: v["label"].to_numpy().astype(np.float32) for k, v in L.items()}
    binary = np.array([len(np.unique(c[~np.isnan(c)][:50_000])) <= 2 for c in Z["fit"].T])
    skip = binary | (np.array(names) == "feat_iculos")
    home_stats = moments(Z["fit"])

    p = LGBM | REG2 | {"objective": "binary", "metric": "auc", "seed": 0}
    data = lgb.Dataset(Z["fit"], y["fit"], params=p)
    model = lgb.train(p, data, 1000, callbacks=[lgb.early_stopping(50, verbose=False)],
                      valid_sets=[lgb.Dataset(Z["stop"], y["stop"], reference=data)])  # fmt: skip
    cols = {n: i for i, n in enumerate(names)}
    design = Design(CORE, groups=EARLY_TIME_GROUPS)
    t = L["fit"]["y_hazard"].cast(pl.Float64).to_numpy()
    ok = ~np.isnan(t)
    design.fit(Z["fit"][ok], cols)
    beta, _ = fit_glm(design(Z["fit"][ok], cols), t[ok])
    scorers = {
        "LightGBM": lambda V: model.predict(V, raw_score=True),
        "Hazard": lambda V: design(V, cols) @ beta,
    }

    codes = L["pool"]["patient_id"].rle_id().to_numpy()
    n_pool = codes[-1] + 1
    result, detail = {}, {}
    q = p | SMALL | {"num_threads": 4}

    def note(name, n, score, threshold):
        e = metrics.evaluate(score, L["score"], threshold)
        result.setdefault(f"{name} | {n}", []).append([e["utility"], e["auroc"]])
        detail[f"{name} | {n}"] = (score, threshold)

    for family, f in scorers.items():
        s_home, s_away, s_pool = f(Z["home_threshold"]), f(Z["score"]), f(Z["pool"])
        thr = metrics.best_threshold(s_home, L["home_threshold"])
        rate = float((s_home >= thr).mean())
        note(f"{family}, as is", 0, s_away, thr)
        for size in SIZES:
            n = min(size or n_pool, n_pool)
            for d in range(draws if n < n_pool else 1):
                chosen = np.random.default_rng(100 + d).permutation(n_pool)[:n]
                r = np.isin(codes, chosen)
                lab, zl = L["pool"].filter(r), Z["pool"][r]
                tag = size or "all"
                note(f"{family}, alarm rate", tag, s_away, np.quantile(s_pool[r], 1 - rate))
                note(f"{family}, threshold", tag, s_away, metrics.best_threshold(s_pool[r], lab))
                stats = moments(zl)
                s2 = f(rescale(Z["score"], stats, home_stats, skip))
                l2 = f(rescale(zl, stats, home_stats, skip))
                note(f"{family}, scale", tag, s2, thr)
                note(f"{family}, scale+alarm rate", tag, s2, np.quantile(l2, 1 - rate))
                note(f"{family}, scale+threshold", tag, s2, metrics.best_threshold(l2, lab))
                if family == "Hazard":
                    continue
                yl, part = y["pool"][r], np.searchsorted(np.sort(chosen), codes[r]) % 3
                for name, start in (("extra trees", s_pool[r]), ("local only", None)):
                    pp = q if start is not None else (q if n < 4000 else p)
                    rounds = ROUNDS if start is not None or n < 4000 else 2 * ROUNDS

                    def grow(m, start=start, pp=pp, rounds=rounds, zl=zl, yl=yl):
                        init = None if start is None else start[m]
                        ds = lgb.Dataset(zl[m], yl[m], init_score=init, params=pp)
                        return lgb.train(pp, ds, rounds)

                    held = np.zeros(len(yl))  # held-out scores, only to choose the threshold
                    for k in range(3):
                        held[part == k] = grow(part != k).predict(zl[part == k], raw_score=True)
                    out = grow(np.ones(len(yl), bool)).predict(Z["score"], raw_score=True)
                    if start is not None:
                        held, out = held + start, out + s_away
                    note(f"LightGBM, {name}", tag, out, metrics.best_threshold(held, lab))

    table = {
        k: {"utility": float(np.mean(v, 0)[0]), "utility_sd": float(np.std(v, 0)[0]),
            "auroc": float(np.mean(v, 0)[1]), "draws": len(v)}
        for k, v in result.items()
    }  # fmt: skip
    if phase == "final":  # last draw of each method, for paired intervals
        scores = {k: v[0] for k, v in detail.items()}
        boot = metrics.bootstrap(scores, {k: v[1] for k, v in detail.items()}, L["score"])
        for k, b in boot.items():
            base = boot[k.split(",")[0] + ", as is | 0"]
            table[k]["utility_ci_last_draw"] = np.percentile(b["utility"], [2.5, 97.5]).tolist()
            table[k]["gain_ci_last_draw"] = np.percentile(
                b["utility"] - base["utility"], [2.5, 97.5]
            ).tolist()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"adapt_{phase}_{home}{away}.json").write_text(json.dumps(table, indent=1))
    for k, v in table.items():
        print(f"{home}->{away} {k:38s} U {v['utility']:+.3f} (sd {v['utility_sd']:.3f}) "
              f"AUROC {v['auroc']:.3f}", *v.get("gain_ci_last_draw", []))  # fmt: skip


if __name__ == "__main__":
    main()
