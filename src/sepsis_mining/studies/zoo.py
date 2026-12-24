"""Fit every model once on training patients (tasks A2, A3, A4) and store it in results/zoo."""

import pickle
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from sepsis_mining.config import RESULTS
from sepsis_mining.data import load_table
from sepsis_mining.gbm import fit_boosted
from sepsis_mining.models import LinearModel, fit_linear
from sepsis_mining.runs import start_run

ZOO = RESULTS / "zoo"
LAST_HOUR = 336


@dataclass(frozen=True)
class Spec:
    name: str
    label: str
    kind: str  # rule / linear / boosted
    features: str
    target: str = "window"
    fit_window: str = "full"
    link: str = "logit"
    use_time: bool = True

    @property
    def risk_type(self) -> str:
        if self.kind == "rule":
            return "rule"
        return "frozen_6h" if self.target == "hazard" else "window_6h"


VM = "values_missingness"
SPECS = (
    Spec("sirs", "SIRS criteria", "rule", "sirs"),
    Spec("hour_rule", "Alarm from hour h", "rule", "hour"),
    Spec("logit_time", "Logistic, ICU time only", "linear", "time_only"),
    Spec("logit_values", "Logistic, values", "linear", "values"),
    Spec("logit_vm", "Logistic, values + missingness", "linear", VM),
    Spec("logit_vm_notime", "Logistic, values + missingness, no ICU time", "linear", VM,
         use_time=False),
    Spec("hazard_time", "Hazard, ICU time only", "linear", "time_only", "hazard"),
    Spec("hazard_values", "Hazard, values", "linear", "values", "hazard"),
    Spec("hazard_vm", "Hazard, values + missingness", "linear", VM, "hazard"),
    Spec("cloglog_values", "Hazard (cloglog), values", "linear", "values", "hazard",
         link="cloglog"),
    Spec("cloglog_vm", "Hazard (cloglog), values + missingness", "linear", VM, "hazard",
         link="cloglog"),
    Spec("logit_values_48", "Logistic, values, first 48 h", "linear", "values",
         fit_window="first48"),
    Spec("logit_vm_48", "Logistic, values + missingness, first 48 h", "linear", VM,
         fit_window="first48"),
    Spec("hazard_values_48", "Hazard, values, first 48 h", "linear", "values", "hazard",
         "first48"),
    Spec("hazard_vm_48", "Hazard, values + missingness, first 48 h", "linear", VM, "hazard",
         "first48"),
    Spec("lgbm_values", "Boosted trees, values", "boosted", "values"),
    Spec("lgbm_vm", "Boosted trees, values + missingness", "boosted", VM),
    Spec("lgbm_all", "Boosted trees, all 262 features", "boosted", "all"),
)  # fmt: skip
BY_NAME = {s.name: s for s in SPECS}


def fit_spec(spec: Spec, train: pl.DataFrame) -> Any:
    if spec.kind == "rule":
        return None
    if spec.kind == "boosted":
        return fit_boosted(train, spec.features, fit_window=spec.fit_window)
    return fit_linear(
        train,
        target=spec.target,
        features=spec.features,
        link=spec.link,
        fit_window=spec.fit_window,
        use_time=spec.use_time,
    )


def risk(spec: Spec, model: Any, rows: pl.DataFrame) -> np.ndarray:
    """6-hour risk (or rule score) for every row."""
    if spec.name == "sirs":
        return rows["sirs"].fill_null(0).cast(pl.Float64).to_numpy() / 4
    if spec.name == "hour_rule":
        return np.minimum(rows["hour"].to_numpy() / LAST_HOUR, 1.0)
    if isinstance(model, LinearModel) and spec.target == "hazard":
        return model.frozen(rows)
    return model.predict(rows)


def load_model(name: str) -> Any:
    """Models are pickles written by run() on this machine; do not load files from elsewhere."""
    return pickle.loads((ZOO / f"{name}.pkl").read_bytes())


def run(only: list[str] | None = None) -> None:
    df, version = load_table()
    train = df.filter(pl.col("split") == "train")
    ZOO.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        if spec.kind == "rule" or (only and spec.name not in only):
            continue
        with start_run(f"fit_{spec.name}", vars(spec), data_version=version, seed=2026) as r:
            model = fit_spec(spec, train)
            path = r.artifact(ZOO / f"{spec.name}.pkl")
            path.write_bytes(pickle.dumps(model))
            if isinstance(model, LinearModel):
                fit = model.fit
                r.metrics |= {
                    "loglik": fit.loglik,
                    "events": fit.n_events,
                    "rows": fit.n_rows,
                    "coefficients": len(fit.coef),
                    "iterations": fit.iterations,
                }
            else:
                r.metrics |= {"trees": model.booster.num_trees()}
        print(spec.name, r.metrics, flush=True)
