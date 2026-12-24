"""Build data/mining/hours.parquet: one row per patient-hour with features, labels and splits.

python -m sepsis_models.data
"""

import hashlib
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl

from sepsis_models.features import build_features
from sepsis_models.paths import MINING, RAW
from sepsis_pipeline.bronze.schema import EXPECTED_HEADER, SOURCE_COLUMNS

SPLIT_SEED = "42"
HORIZON = 6  # K of the future-window target
BATCH_PATIENTS = 5000

# Patients per (hospital, septic) in train / validation / test, from docs/PROJECT.md section 10.
DOCUMENTED_SPLIT = {
    ("A", 0): (12983, 2782, 2781),
    ("A", 1): (1253, 269, 268),
    ("B", 0): (13201, 2829, 2828),
    ("B", 1): (800, 171, 171),
}
DOCUMENTED_ROWS = {"train": 1_083_869, "validation": 233_663, "test": 234_678}


def read_raw() -> pl.DataFrame:
    files = sorted(RAW.glob("training_set?/*.psv"))

    def read(path) -> bytes:
        header, _, body = path.read_bytes().replace(b"\r", b"").partition(b"\n")
        if header.decode() != EXPECTED_HEADER:
            raise ValueError(f"unexpected header in {path}")
        prefix = f"{path.stem}|{path.parent.name[-1]}|".encode()
        return b"".join(prefix + line + b"\n" for line in body.split(b"\n") if line)

    with ThreadPoolExecutor(16) as pool:
        blob = b"".join(pool.map(read, files))
    schema = {"patient_id": pl.String, "hospital": pl.String} | dict.fromkeys(
        SOURCE_COLUMNS, pl.Float64
    )
    df = pl.read_csv(
        io.BytesIO(blob), separator="|", has_header=False, schema=schema, null_values="NaN"
    )
    return df.sort("patient_id", "ICULOS")


def make_split(raw: pl.DataFrame) -> pl.DataFrame:
    """Same deterministic patient split as dbt's patient_split.sql."""
    p = raw.group_by("patient_id", "hospital").agg(pl.col("SepsisLabel").max().alias("septic"))
    p = p.with_columns(
        pl.col("patient_id")
        .map_elements(
            lambda x: hashlib.md5((x + SPLIT_SEED).encode(), usedforsecurity=False).hexdigest(),
            return_dtype=pl.String,
        )
        .alias("h")
    ).sort("hospital", "septic", "h")
    p = p.with_columns(
        pl.int_range(pl.len()).over("hospital", "septic").alias("rn"),
        pl.len().over("hospital", "septic").alias("n"),
    )
    frac = pl.col("rn") / pl.col("n")
    return p.select(
        "patient_id",
        pl.when(frac < 0.70)
        .then(pl.lit("train"))
        .when(frac < 0.85)
        .then(pl.lit("validation"))
        .otherwise(pl.lit("test"))
        .alias("split"),
        pl.when(frac < 0.70).then(1 + pl.col("rn") % 5).cast(pl.Int8).alias("cv_fold"),
    )


def make_labels(raw: pl.DataFrame) -> pl.DataFrame:
    """Targets per patient-hour. T = first hour with SepsisLabel 1 (already ~6 h before onset)."""
    df = raw.select(
        "patient_id",
        "hospital",
        pl.col("SepsisLabel").cast(pl.Int8).alias("label"),
        pl.int_range(pl.len()).over("patient_id").cast(pl.Int32).alias("row"),
        pl.len().over("patient_id").cast(pl.Int32).alias("n"),
    ).with_columns(
        (pl.col("label").max().over("patient_id") == 1).alias("septic"),
        pl.col("label").arg_max().over("patient_id").cast(pl.Int32).alias("first"),
    )
    row, first, septic = pl.col("row"), pl.col("first"), pl.col("septic")
    d = (row - first - 6).cast(pl.Float64)  # hours relative to t_sepsis = first + 6
    at_risk = ~septic | (row <= first)
    prevalent = septic & (first == 0)  # positive from the first row: onset not observed
    return df.select(
        "patient_id",
        "hospital",
        "row",
        "label",
        "septic",
        pl.when(septic).then(first - row).alias("hours_to_label"),
        # discrete-time hazard: event at the current hour, given still at risk. Risk starts at the
        # second row: patients positive in their first row are excluded (onset not observed), so
        # no event can occur there and keeping those rows would bias the early baseline down.
        pl.when(at_risk & ~prevalent & (row > 0))
        .then((septic & (row == first)).cast(pl.Int8))
        .alias("y_hazard"),
        # future window: t < T <= t+K; null after the event and where follow-up is < K hours
        pl.when(septic & (row < first))
        .then((first - row <= HORIZON).cast(pl.Int8))
        .when(~septic & (row < pl.col("n") - HORIZON))
        .then(pl.lit(0, pl.Int8))
        .alias("y_window"),
        # official challenge utility of predicting 1 / 0 at this hour
        pl.when(~septic)
        .then(-0.05)
        .when(d <= -6)
        .then(pl.max_horizontal(d / 6 + 2, pl.lit(-0.05)))
        .when(d <= 3)
        .then(-d / 9 + 1 / 3)
        .otherwise(0.0)
        .alias("u_pos"),
        pl.when(~septic)
        .then(0.0)
        .when(d <= -6)
        .then(0.0)
        .when(d <= 3)
        .then(-2 * d / 9 - 4 / 3)
        .otherwise(0.0)
        .alias("u_neg"),
    )


def check_against_docs(df: pl.DataFrame) -> None:
    got = df.group_by("hospital", "septic", "split").agg(pl.col("patient_id").n_unique().alias("n"))
    counts = {(h, int(s), sp): n for h, s, sp, n in got.iter_rows()}
    for (h, s), expected in DOCUMENTED_SPLIT.items():
        actual = tuple(counts[h, s, sp] for sp in ("train", "validation", "test"))
        if actual != expected:
            raise ValueError(f"split {h}/{s}: {actual} != documented {expected}")
    rows = dict(df["split"].value_counts().iter_rows())
    if rows != DOCUMENTED_ROWS:
        raise ValueError(f"row counts {rows} != documented {DOCUMENTED_ROWS}")


def main() -> None:
    MINING.mkdir(parents=True, exist_ok=True)
    raw = read_raw()
    raw.write_parquet(MINING / "raw.parquet")
    print("raw", raw.shape, flush=True)
    labels = make_labels(raw).join(make_split(raw), on="patient_id", maintain_order="left")
    check_against_docs(labels)
    print("split and row counts match docs/PROJECT.md", flush=True)
    labels.write_parquet(MINING / "labels.parquet")

    # Features in patient batches: bounded memory. Row order equals labels.parquet.
    ids = raw["patient_id"].unique(maintain_order=True)
    parts = []
    for i in range(0, len(ids), BATCH_PATIENTS):
        lo = raw["patient_id"].search_sorted(ids[i])
        hi = raw["patient_id"].search_sorted(ids[min(i + BATCH_PATIENTS, len(ids)) - 1], "right")
        parts.append(MINING / f"part_{i // BATCH_PATIENTS:02d}.parquet")
        build_features(raw[lo:hi]).write_parquet(parts[-1])
        print(parts[-1].name, hi - lo, flush=True)
    del raw
    # One .npy matrix, memory-mapped by the models, so runs do not each load ~1.4 GB.
    cols = [c for c in pl.read_parquet_schema(parts[0]) if c.startswith("feat_")]
    out = np.lib.format.open_memmap(
        MINING / "features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(labels.height, len(cols)),
    )
    at = 0
    for path in parts:
        block = pl.read_parquet(path)
        same = block["patient_id"].equals(labels["patient_id"][at : at + block.height])
        if not same:
            raise ValueError("feature rows are not aligned with labels")
        out[at : at + block.height] = block.select(cols).to_numpy()  # null -> NaN
        at += block.height
    out.flush()
    (MINING / "features.txt").write_text("\n".join(cols), encoding="utf-8")
    for path in parts:
        path.unlink()
    print("features", out.shape)


if __name__ == "__main__":
    main()
