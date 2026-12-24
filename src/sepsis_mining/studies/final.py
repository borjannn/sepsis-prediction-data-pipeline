"""The validation run (E2) and the single, locked test run (E3) of all models and experiments."""

import polars as pl

from sepsis_mining.config import load_config
from sepsis_mining.data import load_table
from sepsis_mining.runs import start_run
from sepsis_mining.studies import behaviour, evaluation, pitfalls


def experiments(split: str, config: str = "final") -> None:
    """All pitfall scorings on one split. For the test split only final_run() may call this."""
    if split == "test" and load_config(config).get("final") is not True:
        raise PermissionError("test split is locked")
    _, version = load_table()
    for study in (pitfalls.leakage, pitfalls.missingness, behaviour.time_artefact,
                  behaviour.calibration_study, behaviour.alarm_study):  # fmt: skip
        with start_run(f"{split}_{study.__name__}", {"split": split}, data_version=version) as r:
            study(r, split)
        print("done:", study.__name__, flush=True)


def validation_run() -> pl.DataFrame:
    table = evaluation.validate()
    experiments("validation")
    return table


def final_run() -> pl.DataFrame:
    table = evaluation.final_test()
    experiments("test")
    return table
