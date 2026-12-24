"""Small helpers shared by the studies."""

import polars as pl

from sepsis_mining.config import TABLES
from sepsis_mining.runs import Run


def save_table(run: Run, table: pl.DataFrame, name: str, digits: int = 5) -> pl.DataFrame:
    TABLES.mkdir(parents=True, exist_ok=True)
    path = run.artifact(TABLES / f"{name}.csv")
    # significant digits, so that small p-values and rates survive the rounding
    floats = pl.selectors.float()
    table.with_columns(floats.round_sig_figs(digits)).write_csv(path)
    return table
