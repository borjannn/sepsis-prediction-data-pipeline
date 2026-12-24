"""LightGBM reference model (D20, D24): one modest configuration, never tuned."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import polars as pl

from sepsis_mining.data import latest_export
from sepsis_mining.features import FEATURE_SETS
from sepsis_mining.models import design
from sepsis_mining.preprocess import Preprocessor
from sepsis_mining.targets import eligible

PARAMS = {
    "objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 200,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "seed": 2026, "deterministic": True, "force_row_wise": True, "verbosity": -1,
    "num_threads": 6,
}  # fmt: skip


def export_matrix(rows: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """All 262 pipeline features plus the ICU hour, missing values kept, in the order of `rows`."""
    scan = pl.scan_parquet(latest_export() / "ml_features_patient_hour", hive_partitioning=False)
    names = [c for c in scan.collect_schema().names() if c.startswith("feat_")]
    keys = rows.select("patient_id", "hour")
    wide = (
        scan.filter(pl.col("meta_split_random").is_in(rows["split"].unique().to_list()))
        .select("patient_id", pl.col("iculos").alias("hour"), pl.col(names).cast(pl.Float32))
        .collect()
    )
    X = keys.join(wide, on=["patient_id", "hour"], how="left", maintain_order="left")
    if X.height != rows.height:
        raise ValueError("export and analysis table do not match")
    return X.drop("patient_id").cast(pl.Float32).to_numpy(), ["hour", *names]


@dataclass
class BoostedModel:
    booster: lgb.Booster
    features: str  # a feature set, or 'all' for the raw export with native missing values
    prep: Preprocessor | None
    target: str = "window"
    fit_window: str = "full"

    def predict(self, rows: pl.DataFrame) -> np.ndarray:
        if self.prep is None:
            X = export_matrix(rows)[0]
        else:
            X = design(rows, self.prep, self.fit_window)[0]
        return self.booster.predict(X, num_threads=PARAMS["num_threads"])


def trees_by_cv(X, y, fold, params, max_trees: int = 1500) -> tuple[int, list[float]]:
    """Number of trees with the lowest mean held-out log loss over the patient-level folds."""
    data = lgb.Dataset(X, y, free_raw_data=False)
    folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in np.unique(fold)]
    result = lgb.cv(
        params | {"metric": "binary_logloss"}, data, max_trees, folds=folds,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )  # fmt: skip
    loss = result["valid binary_logloss-mean"]
    return len(loss), loss


def fit_boosted(
    train: pl.DataFrame,
    features: str = "values",
    *,
    fit_window: str = "full",
    trees: int | None = None,
    params: dict | None = None,
) -> BoostedModel:
    params = PARAMS | (params or {})
    rows = train.filter(pl.Series(eligible(train, "window", fit_window)))
    y = rows["y_window"].to_numpy()
    if features == "all":
        prep, (X, names) = None, export_matrix(rows)
    else:
        prep = Preprocessor(FEATURE_SETS[features]).fit(rows)
        X, names, _ = design(rows, prep, fit_window)
        X = X.astype(np.float32)
    if trees is None:
        trees, _ = trees_by_cv(X, y, rows["cv_fold"].to_numpy(), params)
    booster = lgb.train(
        params, lgb.Dataset(X, y, feature_name=[f"f{i}" for i in range(len(names))]), trees
    )
    booster.names_ = names
    return BoostedModel(booster, features, prep, "window", fit_window)
