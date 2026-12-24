"""Can the interpretable hazard model be improved? Cross-validation on training patients only.

    python -m sepsis_models.flexible cv100 [specification[@label] ...]    # cv100: ridge 100
    python -m sepsis_models.flexible final                                # test patients, once

Each step adds one readable thing: curves instead of straight lines, "never measured" flags, more
variables, a few interactions. Everything uses the first 48 recorded hours. The alarm threshold of
a fold comes from the held-out scores of the other four folds.
"""

import json
import sys
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from sepsis_models import metrics
from sepsis_models.linear import CORE, EARLY_TIME_GROUPS, LOG, Design, fit_glm, inverse_link
from sepsis_models.paths import RESULTS
from sepsis_models.run import LGBM, load, take

HOURS = 48
PROCESS = [f"{v}_hours_since" for v in ("lactate", "wbc", "creatinine", "temp")] + [
    "lab_draw_hours_24h",
    "n_labs_measured",
]
REG2 = {"num_leaves": 8, "min_data_in_leaf": 2000, "lambda_l2": 100, "feature_fraction": 0.3}

BINARY = {"gender", "sirs_temp", "sirs_wbc"}
EXTRA = [
    "hosp_adm_time",
    "o2sat_min_24h",
    "temp_min_24h",
    "temp_mean_6h",
    "sbp_min_24h",
    "resp_max_6h",
    "hr_delta_6h",
    "resp_delta_6h",
    "map_delta_6h",
    "alkalinephos_last",
    "base_excess_last",
    "calcium_last",
    "ptt_last",
    "sofa_partial",
    "delta_sofa_partial_24h",
    "n_abnormal",
    "fio2_hours_since",
    "paco2_hours_since",
    "alkalinephos_hours_since",
]
# Pairs whose joint effect has a clinical or data reason; "time" is log ICU hours.
PAIRS = [
    ("time", "hr_last"),
    ("time", "resp_mean_24h"),
    ("time", "temp_max_24h"),
    ("time", "fio2_last"),
    ("time", "hosp_adm_time"),
    ("temp_max_24h", "wbc_last"),
    ("temp_max_24h", "hr_last"),
    ("lactate_last", "map_min_24h"),
    ("resp_mean_24h", "fio2_last"),
]
EXTRA_LOG = {"alkalinephos_last", "ptt_last"}


def restricted_cubic(x, knots):
    """Natural cubic spline basis without the linear term: straight lines beyond the end knots."""
    k = np.asarray(knots, float)
    cube = lambda a: np.maximum(a, 0) ** 3  # noqa: E731
    last, span = k[-1] - k[-2], (k[-1] - k[0]) ** 2
    return [
        (
            cube(x - k[j])
            - cube(x - k[-2]) * (k[-1] - k[j]) / last
            + cube(x - k[-1]) * (k[-2] - k[j]) / last
        )
        / span
        for j in range(len(k) - 2)
    ]


@dataclass
class FlexibleDesign:
    """Preprocessing learned from the rows given to fit(), then applied unchanged."""

    names: list[str]
    curves: bool = False
    flags: bool = False
    pairs: list = field(default_factory=list)
    state: dict = field(default_factory=dict)
    terms: list = field(default_factory=list)

    @staticmethod
    def _raw(X, cols, n):
        if n == "time":
            return np.log(np.maximum(X[:, cols["feat_iculos"]].astype(float), 1))
        v = X[:, cols[f"feat_{n}"]].astype(float)
        if n == "hosp_adm_time":  # hours before ICU admission, negative
            return np.log1p(np.maximum(-v, 0))
        if n in LOG or n in EXTRA_LOG or n.endswith("_hours_since") or n in PROCESS:
            return np.log1p(np.maximum(v, 0))
        return v

    def _columns(self, X, cols, learn):
        st, out, terms, plain = self.state, [], [], {}

        def add(term, v):
            if learn:
                st["scale", term] = (v.mean(), v.std())
            mean, sd = st["scale", term]
            if sd > 1e-8:
                out.append((v - mean) / sd)
                terms.append(term)
                return out[-1]
            return np.zeros(len(v))

        for n in ["time", *self.names]:
            v = self._raw(X, cols, n)
            missing = np.isnan(v)
            if learn:
                q = np.nanpercentile(v, [1, 5, 35, 50, 65, 95, 99])
                st["q", n] = q
                st["flag", n] = 0.005 < missing.mean() < 0.995
            q = st["q", n]
            v = np.where(missing, q[3], np.clip(v, q[0], q[-1]))
            plain[n] = add(n, v)
            knots = np.unique(q[[1, 2, 4, 5]])
            if self.curves and n not in BINARY and len(knots) >= 3:
                for j, c in enumerate(restricted_cubic(v, knots)):
                    add(f"{n} (curve {j + 1})", c)
            if self.flags and st["flag", n]:
                add(f"{n} missing", missing.astype(float))
        for a, b in self.pairs:
            add(f"{a} x {b}", plain[a] * plain[b])
        if learn:
            self.terms = ["intercept", *terms]
        return np.column_stack([np.ones(len(X)), *out])

    def fit(self, X, cols):
        self._columns(X, cols, True)
        return self

    def __call__(self, X, cols):
        return self._columns(X, cols, False)


BASE = [*CORE, *PROCESS]
SPECS = {
    "current": lambda: Design(CORE, PROCESS, groups=EARLY_TIME_GROUPS),
    "curves": lambda: FlexibleDesign(BASE, curves=True),
    "curves+flags": lambda: FlexibleDesign(BASE, curves=True, flags=True),
    "straight+flags+extra": lambda: FlexibleDesign([*BASE, *EXTRA], flags=True),
    "curves+flags+extra": lambda: FlexibleDesign([*BASE, *EXTRA], curves=True, flags=True),
    "curves+flags+extra+pairs": lambda: FlexibleDesign(
        [*BASE, *EXTRA], curves=True, flags=True, pairs=PAIRS
    ),
}
COLUMNS = ["iculos", *BASE, *EXTRA]


def recent_risk(h, codes, hours):
    """Chance that the event happened within the last `hours` hours, from hourly hazards.

    The challenge label stays 1 after the event, so this is closer to it than the hazard of the
    current hour alone. It uses current and past rows only. Rows must be sorted by patient, hour.
    """
    if hours == 1:
        return h
    total = np.cumsum(-np.log1p(-np.clip(h, 0, 1 - 1e-9)))
    start = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    first = np.repeat(start, np.diff(np.r_[start, len(h)]))
    before = np.maximum(np.arange(len(h)) - hours, first - 1)
    return -np.expm1(-(total - np.where(before >= 0, total[before], 0)))


def fit_hazard(make, Z, y, local, ridge):
    ok = ~np.isnan(y)
    design = make().fit(Z[ok], local)
    beta, se = fit_glm(design(Z[ok], local), y[ok].astype(float), ridge=ridge)
    return design, beta, se


def cv_utility(score, fold, labels):
    """Pooled held-out utility and alarms; each fold's threshold comes from the other folds."""
    alarm = np.zeros(len(score), bool)
    for k in np.unique(fold):
        rest = fold != k
        alarm[~rest] = score[~rest] >= metrics.best_threshold(score[rest], labels.filter(rest))
    return metrics.utility(alarm, labels), alarm


def training_rows():
    labels, names, X = load()
    keep = ((labels["split"] == "train") & (labels["row"] < HOURS)).to_numpy()
    return labels.filter(keep), names, X, np.flatnonzero(keep)


def cross_validate(chosen, ridges=(1.0, 100.0, 1000.0)):
    labels, names, X, rows = training_rows()
    where = {n: i for i, n in enumerate(names)}
    local = {f"feat_{n}": i for i, n in enumerate(COLUMNS)}
    Z = take(X, rows, [where[f"feat_{n}"] for n in COLUMNS])
    fold = labels["cv_fold"].to_numpy()
    y = labels["y_hazard"].cast(pl.Float64).to_numpy()
    full = labels["label"].cast(pl.Float64).to_numpy()
    codes = labels["patient_id"].rle_id().to_numpy()
    risk = ~np.isnan(y)
    out = {}
    for spec in chosen:
        spec, _, target = spec.partition("@")
        for ridge in ridges:
            h = np.empty(len(y))
            for k in range(1, 6):
                fit, held = fold != k, fold == k
                t = full if target == "label" else y
                design, beta, _ = fit_hazard(SPECS[spec], Z[fit], t[fit], local, ridge)
                h[held] = inverse_link(design(Z[held], local) @ beta, "logit")
            p = np.clip(h[risk], 1e-9, 1)
            loglik = float(np.sum(y[risk] * np.log(p) + (1 - y[risk]) * np.log1p(-p)))
            for hours in (1, 6, 12):
                s = recent_risk(h, codes, hours)
                u, _alarm = cv_utility(s, fold, labels)
                name = f"{spec}{'@label' if target else ''} | ridge {ridge:g} | {hours} h"
                out[name] = report(name, u, s, labels, len(beta), loglik)
    return out


def report(name, u, s, labels, k, loglik=float("nan")):
    w = labels["y_window"].is_not_null().to_numpy()
    r = {
        "utility": u,
        "auroc": metrics.ranking(labels["label"].to_numpy(), s)[0],
        "onset6h_auroc": metrics.ranking(labels["y_window"].to_numpy()[w], s[w])[0],
        "coefficients": k,
        "hazard_loglik": loglik,
    }
    print(f"{name:52s} k={k:3d} U {u:.3f} AUROC {r['auroc']:.3f} onset6h {r['onset6h_auroc']:.3f} "
          f"loglik {loglik:.1f}", flush=True)  # fmt: skip
    return r


def boosted_reference(target):
    """LightGBM on the same folds. Trees are counted by early stopping, then refitted on 4 folds."""
    import lightgbm as lgb

    labels, names, X, rows = training_rows()
    fold = labels["cv_fold"].to_numpy()
    codes = labels["patient_id"].rle_id().to_numpy()
    Z = take(X, rows, list(range(len(names))))
    y = labels[target].cast(pl.Float32).to_numpy()
    ok, h = ~np.isnan(y), np.empty(len(y))
    p = LGBM | REG2 | {"objective": "binary", "metric": "auc", "seed": 0}
    for k in range(1, 6):
        stop = k % 5 + 1
        inner = lgb.Dataset(Z[ok & (fold != k) & (fold != stop)],
                            y[ok & (fold != k) & (fold != stop)], params=p)  # fmt: skip
        check = lgb.Dataset(Z[ok & (fold == stop)], y[ok & (fold == stop)], reference=inner)
        calls = [lgb.early_stopping(50, verbose=False)]
        rounds = lgb.train(p, inner, 1000, valid_sets=[check], callbacks=calls).best_iteration
        outer = lgb.Dataset(Z[ok & (fold != k)], y[ok & (fold != k)], params=p)
        h[fold == k] = lgb.train(p, outer, rounds).predict(Z[fold == k])
    out = {}
    for hours in (1, 6, 12) if target == "y_hazard" else (1,):
        s = recent_risk(h, codes, hours)
        name = f"LightGBM on {target} | {hours} h"
        out[name] = report(name, cv_utility(s, fold, labels)[0], s, labels, 0)
    return out


# Fixed from the cross-validation, before the test patients were scored. Interactions were left out:
# they raised held-out utility by 0.001 (hazard) and 0.005 (label).
FINAL = {
    "Hazard, current": ("current", "y_hazard", 1.0),
    "Hazard, improved": ("curves+flags+extra", "y_hazard", 100.0),
    "Same design, challenge label": ("curves+flags+extra", "label", 100.0),
}
LGBM_RUN = "lgbm_label_all_AB_s0_reg2_h48"
FINAL_COMPARISONS = [
    ("Hazard, improved", "Hazard, current"),
    ("Same design, challenge label", "Hazard, improved"),
    ("LightGBM, challenge label", "Same design, challenge label"),
]


def final():
    """Fit on all training patients, threshold on validation, one scoring of the test patients."""
    labels, names, X = load()
    where = {n: i for i, n in enumerate(names)}
    local = {f"feat_{n}": i for i, n in enumerate(COLUMNS)}
    L, Z = {}, {}
    for part in ("train", "validation", "test"):
        rows = np.flatnonzero(((labels["split"] == part) & (labels["row"] < HOURS)).to_numpy())
        L[part] = labels[rows]
        Z[part] = take(X, rows, [where[f"feat_{n}"] for n in COLUMNS])
    score, thr, models = {}, {}, {}
    for name, (spec, target, ridge) in FINAL.items():
        y = L["train"][target].cast(pl.Float64).to_numpy()
        ok = ~np.isnan(y)
        design = SPECS[spec]().fit(Z["train"][ok], local)
        # hours of one patient share the label, so those errors are clustered by patient
        group = L["train"]["patient_id"].rle_id().to_numpy()[ok]
        cluster = np.unique(group, return_inverse=True)[1] if target == "label" else None
        beta, se = fit_glm(design(Z["train"][ok], local), y[ok], ridge=ridge, cluster=cluster)
        val, score[name] = (
            inverse_link(design(Z[k], local) @ beta, "logit") for k in ("validation", "test")
        )
        thr[name] = metrics.best_threshold(val, L["validation"])
        truth = L["test"][target].cast(pl.Float64).to_numpy()
        at_risk = ~np.isnan(truth)
        models[name] = {
            "validation": metrics.evaluate(val, L["validation"], thr[name]),
            "calibration": metrics.calibration(truth[at_risk], score[name][at_risk]),
            "coefficients": [
                {"term": t, "beta": b, "se": e}
                for t, b, e in zip(design.terms, beta.tolist(), se.tolist(), strict=True)
            ],
        }
    # the earlier 48-hour LightGBM, with the threshold it already had
    name = "LightGBM, challenge label"
    old = pl.read_parquet(RESULTS / "predictions" / f"{LGBM_RUN}.parquet")
    run = json.loads((RESULTS / "runs" / f"{LGBM_RUN}.json").read_text(encoding="utf-8"))
    old = (
        L["test"]
        .select("patient_id", "row")
        .join(old, on=["patient_id", "row"], how="left", maintain_order="left")
    )
    assert old["score"].null_count() == 0
    score[name], thr[name], models[name] = old["score"].to_numpy(), run["threshold"], {}
    models[name]["validation"] = run["validation"]
    boot = metrics.bootstrap(score, thr, L["test"])
    ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist()  # noqa: E731
    for m in score:
        models[m]["test"] = metrics.evaluate(score[m], L["test"], thr[m])
        models[m]["ci"] = {k: ci(v) for k, v in boot[m].items()}
        v, t, c = models[m]["validation"], models[m]["test"], models[m]["ci"]
        print(f"{m:30s} val U {v['utility']:.3f} AUROC {v['auroc']:.3f} | test U "
              f"{t['utility']:.3f} {np.round(c['utility'], 3)} AUROC {t['auroc']:.3f} "
              f"{np.round(c['auroc'], 3)} false alarms {t['nonseptic_patients_alarmed']:.3f} "
              f"predicted {models[m].get('calibration', {}).get('mean_predicted', 0):.4f} observed "
              f"{models[m].get('calibration', {}).get('observed_rate', 0):.4f}")  # fmt: skip
    differences = []
    for a, b in FINAL_COMPARISONS:
        d = {
            k: [models[a]["test"][k] - models[b]["test"][k], *ci(boot[a][k] - boot[b][k])]
            for k in ("utility", "auroc")
        }
        differences.append({"a": a, "b": b, **d})
        print(a, "minus", b, {k: np.round(v, 3).tolist() for k, v in d.items()})
    return {"models": models, "comparisons": differences}


def main():
    kind, *args = sys.argv[1:]
    out = {}
    if kind.startswith("cv"):  # "cv" tries three ridge values
        ridges = (float(kind[2:]),) if kind[2:] else (1.0, 100.0, 1000.0)
        out = cross_validate(args or list(SPECS), ridges)
    elif kind == "final":
        out = final()
    elif kind == "lgbm":
        for target in args:
            out |= boosted_reference(target)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"flexible_{'_'.join([kind, *args]).replace('+', '-').replace('@', '-')}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
