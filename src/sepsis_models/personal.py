"""Extra features: each patient compared with themselves, and joint worsening.

    python -m sepsis_models.personal     # writes data/mining/personal.npy

Every value at hour t uses hours <= t of the same patient only (tested by cutting records short).
"""

import numpy as np
import polars as pl

from sepsis_models.features import PID, clean
from sepsis_models.paths import MINING

VITALS = ["hr", "sbp", "map", "resp", "temp", "o2sat"]
# +1: higher is worse, -1: lower is worse
WORSE = {"hr": 1, "sbp": -1, "map": -1, "resp": 1, "temp": 1, "o2sat": -1}
LABS = [
    "wbc",
    "lactate",
    "creatinine",
    "bun",
    "platelets",
    "bilirubin_total",
    "glucose",
    "hco3",
    "ph",
    "paco2",
    "base_excess",
    "hgb",
    "potassium",
    "calcium",
    "fio2",
]


def build_personal(raw: pl.DataFrame) -> pl.DataFrame:
    """raw must be sorted by (patient_id, ICULOS)."""
    c = pl.col
    df = clean(raw).with_columns(
        (c("hr") / c("sbp")).alias("shock"), pl.int_range(pl.len()).over(PID).alias("row")
    )
    over = lambda e: e.over(PID)  # noqa: E731
    out = []
    for v in [*VITALS, "shock"]:
        x = c(v).cast(pl.Float64)
        n = over(x.is_not_null().cum_sum())
        mean = over(x.fill_null(0).cum_sum()) / n
        var = over((x * x).fill_null(0).cum_sum()) / n - mean**2
        sd = pl.when(n >= 4).then(var.clip(0).sqrt())
        recent = over(x.rolling_mean(3, min_samples=1))
        # own normal: the first six recorded hours, known from hour 7 on
        start = over(pl.when(c("row") < 6).then(x).cum_sum().forward_fill()) / over(
            pl.when(c("row") < 6).then(x).is_not_null().cum_sum()
        )
        out += [
            recent.alias(f"{v}_mean_3h"),
            (recent - mean).alias(f"{v}_from_own_mean"),
            ((recent - mean) / (sd + 0.05 * mean.abs() + 1e-3)).alias(f"{v}_own_z"),
            pl.when(c("row") >= 6).then(recent - start).alias(f"{v}_from_own_start"),
            (over(x.ewm_mean(half_life=2, ignore_nulls=True))
             - over(x.ewm_mean(half_life=12, ignore_nulls=True))).alias(f"{v}_fast_minus_slow"),
            (over(x.rolling_mean(6, min_samples=1))
             - over(x.shift(6).rolling_mean(6, min_samples=1))).alias(f"{v}_6h_vs_previous_6h"),
            over(x.diff().abs().rolling_mean(12, min_samples=2)).alias(f"{v}_roughness_12h"),
        ]  # fmt: skip
    for v in LABS:
        seen = c(v).is_not_null()
        filled = over(c(v).forward_fill())
        # value of the measurement before the latest one, and the time between the two
        before = over(pl.when(seen).then(over(c(v).forward_fill().shift(1))).forward_fill())
        at = pl.when(seen).then(c("iculos"))
        gap = over(pl.when(seen).then(at - over(at.forward_fill().shift(1))).forward_fill())
        out += [
            (filled - before).alias(f"{v}_change_last_two"),
            gap.cast(pl.Float64).alias(f"{v}_hours_between_last_two"),
            over(seen.cum_sum()).cast(pl.Float64).alias(f"{v}_times_measured"),
            over(c(v).cum_max().forward_fill()).alias(f"{v}_max_so_far"),
            over(c(v).cum_min().forward_fill()).alias(f"{v}_min_so_far"),
        ]
    df = df.select(PID, "iculos", "row", *out)
    z = [c(f"{v}_own_z") * s for v, s in WORSE.items()]
    score = pl.mean_horizontal(z)
    df = df.with_columns(
        score.alias("worse_mean_z"),
        pl.max_horizontal(z).alias("worse_max_z"),
        pl.sum_horizontal((e > 1).fill_null(False) for e in z).cast(pl.Float64).alias("n_worse"),
    ).with_columns(
        c("worse_mean_z").rolling_mean(6, min_samples=1).over(PID).alias("worse_mean_z_6h"),
        c("n_worse").rolling_sum(6, min_samples=1).over(PID).alias("n_worse_6h"),
        c("n_worse").cum_sum().over(PID).alias("n_worse_so_far"),
    )
    keep = [x for x in df.columns if x not in {PID, "iculos", "row"}]
    return df.select(PID, "iculos", *[c(x).cast(pl.Float32).alias(f"feat_{x}") for x in keep])


def main():
    raw = pl.read_parquet(MINING / "raw.parquet")
    ids = raw[PID].unique(maintain_order=True)
    out, at = None, 0
    for i in range(0, len(ids), 8000):
        lo = raw[PID].search_sorted(ids[i])
        hi = raw[PID].search_sorted(ids[min(i + 8000, len(ids)) - 1], "right")
        block = build_personal(raw[lo:hi]).drop(PID, "iculos")
        if out is None:
            out = np.lib.format.open_memmap(
                MINING / "personal.npy", mode="w+", dtype=np.float32, shape=(len(raw), block.width)
            )
            (MINING / "personal.txt").write_text("\n".join(block.columns), encoding="utf-8")
        out[lo:hi] = block.to_numpy()
        at += hi - lo
        print(at, flush=True)
    out.flush()


if __name__ == "__main__":
    main()
