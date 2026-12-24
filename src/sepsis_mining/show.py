"""Display helpers for the notebooks: saved tables and figures, so numbers match the paper."""

import polars as pl
from IPython.display import Image, display

from sepsis_mining.config import FIGURES, TABLES

pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_cols(20)
pl.Config.set_fmt_str_lengths(90)
pl.Config.set_float_precision(3)
pl.Config.set_tbl_hide_column_data_types(True)
pl.Config.set_tbl_hide_dataframe_shape(True)


def table(name: str) -> pl.DataFrame:
    return pl.read_csv(TABLES / f"{name}.csv", infer_schema_length=None)


def figure(name: str, width: int = 900) -> None:
    display(Image(FIGURES / f"{name}.png", width=width))
