"""Controlled demonstrations of two leaks (Phase 7). One thing changes per comparison.

    python -m sepsis_mining.pitfalls

Uses training and validation patients only; the test patients stay untouched.
"""

import json

import numpy as np

from sepsis_mining import metrics
from sepsis_mining.features import feature_sets
from sepsis_mining.linear import CORE, Design, fit_glm, inverse_link
from sepsis_mining.paths import RESULTS
from sepsis_mining.run import LGBM, load, take

HORIZON = 6


def split_leak(labels, names, X, seed=0) -> dict:
    """Same rows, same model, same 80/20 ratio: random patients vs random rows."""
    import lightgbm as lgb

    rows = np.flatnonzero((labels["split"] != "test").to_numpy())
    chosen = feature_sets(names)["all"]
    Z = take(X, rows, [names.index(n) for n in chosen])
    y = labels["label"].to_numpy()[rows]
    codes = labels["patient_id"].rle_id().to_numpy()[rows]
    rng = np.random.default_rng(seed)
    held_patient = (rng.random(codes.max() + 1) < 0.2)[codes]
    held_row = rng.random(len(rows)) < 0.2
    out = {}
    for name, held in (("patient_split", held_patient), ("row_split", held_row)):
        p = LGBM | {
            "objective": "binary",
            "seed": seed,
            "num_leaves": 127,
            "min_data_in_leaf": 50,
            "lambda_l2": 0.0,
            "learning_rate": 0.1,
        }
        b = lgb.train(p, lgb.Dataset(Z[~held], y[~held], params=p), 300)
        a, ap = metrics.ranking(y[held], b.predict(Z[held]))
        out[name] = {"auroc": a, "auprc": ap}
    return out


def chained_risk(h: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """1 - prod_{k=1..K}(1 - h(t+k)) from the stay's real future rows (the leak)."""
    log_s = np.log1p(-np.clip(h, 0, 1 - 1e-9))
    total = np.zeros(len(h))
    for k in range(1, HORIZON + 1):
        same = codes[k:] == codes[:-k]
        total[:-k] += np.where(same, log_s[k:], 0)
    return -np.expm1(total)


def hazard_leak(labels, names, X) -> dict:
    """Predict onset within 6 h from the hazard model: future covariates vs current ones only."""
    import lightgbm as lgb

    fit = ((labels["split"] == "train") & labels["y_hazard"].is_not_null()).to_numpy()
    rows, valid = np.flatnonzero(fit), np.flatnonzero((labels["split"] == "validation").to_numpy())
    y = labels["y_hazard"].to_numpy()[rows].astype(float)
    codes = labels["patient_id"].rle_id().to_numpy()[valid]
    target = labels["y_window"].to_numpy()[valid]
    use = ~np.isnan(target)

    wanted = ["iculos", *CORE]
    local = {f"feat_{n}": i for i, n in enumerate(wanted)}
    idx = [names.index(f"feat_{n}") for n in wanted]
    Z, V = take(X, rows, idx), take(X, valid, idx)
    design = Design(CORE).fit(Z, local)
    beta, _ = fit_glm(design(Z, local), y)
    h_logit = inverse_link(design(V, local) @ beta, "logit")
    # honest chain: freeze today's covariates, let only the ICU clock advance
    log_s = np.zeros(len(V))
    for k in range(1, HORIZON + 1):
        W = V.copy()
        W[:, 0] += k
        log_s += np.log1p(-inverse_link(design(W, local) @ beta, "logit"))
    frozen = -np.expm1(log_s)

    chosen = feature_sets(names)["all"]
    idx = [names.index(n) for n in chosen]
    p = LGBM | {
        "objective": "binary",
        "num_leaves": 8,
        "min_data_in_leaf": 2000,
        "lambda_l2": 100.0,
    }
    b = lgb.train(p, lgb.Dataset(take(X, rows, idx), y, params=p), 200)
    h_tree = b.predict(take(X, valid, idx))

    out = {}
    for name, s in (
        ("logit: hazard now (honest)", h_logit),
        ("logit: chained, covariates frozen (honest)", frozen),
        ("logit: chained, real future covariates (LEAK)", chained_risk(h_logit, codes)),
        ("trees: hazard now (honest)", h_tree),
        ("trees: chained, real future covariates (LEAK)", chained_risk(h_tree, codes)),
    ):
        a, ap = metrics.ranking(target[use], s[use])
        out[name] = {"auroc": a, "auprc": ap, "mean_risk": float(s[use].mean())}
    out["observed_rate"] = float(target[use].mean())
    return out


def main() -> None:
    labels, names, X = load()
    result = {"hazard_chain": hazard_leak(labels, names, X), "split": split_leak(labels, names, X)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "pitfalls.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
