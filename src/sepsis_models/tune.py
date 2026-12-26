"""Guided hyperparameter search for LightGBM on TRAINING patients only.

    python -m sepsis_models.tune 14     # 14 more trials; several workers can share one study

Every trial is a full five-fold cross-validation. The aim is the mean of held-out utility and
AUROC, because utility alone is noisy. The best of many trials always looks a little too good, so
the winner is checked once on validation patients, which this file never reads.
"""

import os
import sys

import numpy as np
import optuna

from sepsis_models import metrics
from sepsis_models.explore import OUT, THREADS, design, rows_of, summary, target
from sepsis_models.flexible import REG2
from sepsis_models.run import LGBM

BLOCKS = "engineered personal site"
STUDY = "lightgbm"
FIXED = {"max_bin": 63, "learning_rate": 0.05, "feature_pre_filter": False}


def study():
    OUT.mkdir(parents=True, exist_ok=True)
    return optuna.create_study(
        study_name=STUDY,
        storage=f"sqlite:///{OUT / 'tuning.db'}",
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(
            multivariate=True, constant_liar=True, seed=os.getpid(), n_startup_trials=12
        ),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1),
    )


def space(trial):
    return {
        "num_leaves": trial.suggest_int("num_leaves", 3, 48, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 200, 10_000, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1, 3000, log=True),
        "lambda_l1": trial.suggest_float("lambda_l1", 0.01, 100, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.03, 0.8, log=True),
        "feature_fraction_bynode": trial.suggest_float("feature_fraction_bynode", 0.2, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.3, 1.0),
        "path_smooth": trial.suggest_float("path_smooth", 0.1, 1000, log=True),
        "extra_trees": trial.suggest_categorical("extra_trees", [False, True]),
    }


def main():
    import lightgbm as lgb

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    labels, rows, names, X = rows_of()
    fold = labels["cv_fold"].to_numpy()
    Z = design(BLOCKS, labels, rows, names, X)[0]
    y, _ = target(labels, "label", None)
    base = LGBM | FIXED | {"objective": "binary", "metric": "auc", "seed": 0}
    base |= {"num_threads": THREADS, "bagging_freq": 1}
    data = {}
    for k in range(1, 6):
        stop = k % 5 + 1
        fit = (fold != k) & (fold != stop)
        d = lgb.Dataset(Z[fit], y[fit], params=base, free_raw_data=True).construct()
        c = lgb.Dataset(Z[fold == stop], y[fold == stop], reference=d, params=base).construct()
        data[k] = (d, c, Z[fold == k], fold == k)
    del Z

    def objective(trial):
        p, score, seen = base | space(trial), np.empty(len(y)), 0.0
        for i, (d, c, held, mask) in enumerate(data.values()):
            calls = [lgb.early_stopping(40, verbose=False)]
            m = lgb.train(p, d, 1500, valid_sets=[c], callbacks=calls)
            score[mask] = m.predict(held)
            seen += metrics.ranking(y[mask], score[mask])[0]
            trial.report(seen / (i + 1), i)
            if trial.should_prune():
                raise optuna.TrialPruned
        r, _alarm = summary(score, labels, fold)
        for key, v in r.items():
            trial.set_user_attr(key, v)
        np.save(OUT / f"trial_{trial.number}.npy", score.astype(np.float32))
        print(f"trial {trial.number}: U {r['utility']:.4f} AUROC {r['auroc']:.4f}", flush=True)
        return (r["utility"] + r["auroc"]) / 2

    s = study()
    if not s.trials:  # start from the settings used so far
        s.enqueue_trial(
            {k: v for k, v in REG2.items()}
            | {"lambda_l1": 0.01, "feature_fraction_bynode": 1.0, "bagging_fraction": 1.0}
            | {"path_smooth": 0.1, "extra_trees": False}
        )
    s.optimize(objective, n_trials=int(sys.argv[1]))


if __name__ == "__main__":
    main()
