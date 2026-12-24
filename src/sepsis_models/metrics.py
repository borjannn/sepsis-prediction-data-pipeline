"""Evaluation: official challenge utility, ranking, calibration and alarm behaviour.

`labels` is always a frame with the columns of labels.parquet, in the row order of the scores.
Thresholds are chosen on validation only (best_threshold) and then applied unchanged.
"""

import numpy as np
import polars as pl


def _best_mask(labels: pl.DataFrame) -> np.ndarray:
    """Hours the official 'best' predictor flags: t_sepsis-12 .. t_sepsis+3, t_sepsis=T+6."""
    d = labels["hours_to_label"].fill_null(10_000).to_numpy()
    return (d >= -9) & (d <= 6)


def utility_parts(alarm: np.ndarray, labels: pl.DataFrame) -> tuple[np.ndarray, ...]:
    up, un = labels["u_pos"].to_numpy(), labels["u_neg"].to_numpy()
    return np.where(alarm, up, un), un, np.where(_best_mask(labels), up, un)


def utility(alarm: np.ndarray, labels: pl.DataFrame) -> float:
    """Normalised challenge utility: 1 = perfect, 0 = never raise an alarm."""
    observed, inaction, best = (x.sum() for x in utility_parts(alarm, labels))
    return float((observed - inaction) / (best - inaction))


def best_threshold(score: np.ndarray, labels: pl.DataFrame) -> float:
    """Exact utility-maximising threshold (alarm if score >= threshold)."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    gain = np.cumsum((labels["u_pos"] - labels["u_neg"]).to_numpy()[order])
    last_of_tie = np.append(s[1:] != s[:-1], True)
    gain = np.where(last_of_tie, gain, -np.inf)
    k = int(np.argmax(gain))
    if gain[k] <= 0:
        return float("inf")
    return float((s[k] + s[k + 1]) / 2) if k + 1 < len(s) else float(s[k])


def ranking(
    y: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None
) -> tuple[float, float]:
    """(AUROC, average precision), tie-aware, with optional row weights."""
    order = np.argsort(-score, kind="stable")
    s, y = score[order], y[order].astype(float)
    w = np.ones_like(y) if weight is None else weight[order].astype(float)
    end = np.append(s[1:] != s[:-1], True)
    tp, fp = np.cumsum(w * y)[end], np.cumsum(w * (1 - y))[end]
    tpr, fpr = np.append(0, tp / tp[-1]), np.append(0, fp / fp[-1])
    precision = tp / np.maximum(tp + fp, 1e-12)
    return float(np.trapezoid(tpr, fpr)), float((np.diff(tpr) * precision).sum())


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    """Brier score, its skill against the base rate, and equal-count reliability bins."""
    order = np.argsort(p, kind="stable")
    table = [[float(p[i].mean()), float(y[i].mean())] for i in np.array_split(order, bins)]
    brier = float(np.mean((p - y) ** 2))
    base = float(y.mean())
    return {
        "brier": brier,
        "brier_skill": 1 - brier / (base * (1 - base)),
        "mean_predicted": float(p.mean()),
        "observed_rate": base,
        "bins": table,
    }


def alarms(alarm: np.ndarray, labels: pl.DataFrame) -> dict:
    """What a ward would see. Lead time is to clinical onset (first label hour + 6)."""
    p = (
        labels.select("patient_id", "septic", "row", "hours_to_label")
        .with_columns(pl.Series("alarm", alarm))
        .group_by("patient_id")
        .agg(
            pl.col("septic").first(),
            pl.col("alarm").any().alias("any"),
            pl.col("alarm").sum().alias("hours"),
            (pl.col("hours_to_label").filter(pl.col("alarm")).first() + 6).alias("lead"),
            pl.len().alias("n"),
        )
    )
    sep, non = p.filter(pl.col("septic")), p.filter(~pl.col("septic"))
    lead = sep["lead"].drop_nulls()
    return {
        "septic_alarmed_before_onset": float((lead > 0).sum() / sep.height),
        "septic_alarmed_6h_before_onset": float((lead >= 6).sum() / sep.height),
        "median_lead_hours": float(lead.median()) if len(lead) else None,
        "nonseptic_patients_alarmed": float(non["any"].mean()),
        "false_alarm_hours_per_100_patient_hours": float(100 * non["hours"].sum() / non["n"].sum()),
        "patient_precision": float(sep["any"].sum() / max(p["any"].sum(), 1)),
    }


def evaluate(score: np.ndarray, labels: pl.DataFrame, threshold: float) -> dict:
    """All headline metrics. Rankings use the same two targets for every model."""
    alarm = score >= threshold
    risk = labels["y_window"].is_not_null().to_numpy()
    auroc, auprc = ranking(labels["label"].to_numpy(), score)
    w_auroc, w_auprc = ranking(labels["y_window"].to_numpy()[risk], score[risk])
    return {
        "utility": utility(alarm, labels),
        "auroc": auroc,
        "auprc": auprc,
        "onset6h_auroc": w_auroc,
        "onset6h_auprc": w_auprc,
        **alarms(alarm, labels),
    }


def bootstrap(
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
    labels: pl.DataFrame,
    n: int = 300,
    seed: int = 0,
) -> dict[str, dict[str, np.ndarray]]:
    """Patient-level bootstrap. The same resamples are used for every model (paired)."""
    codes = labels["patient_id"].rle_id().to_numpy()
    m = int(codes[-1]) + 1
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(n)])
    y = labels["label"].to_numpy()
    out = {}
    for name, s in scores.items():
        per = [np.bincount(codes, x, m) for x in utility_parts(s >= thresholds[name], labels)]
        obs, ina, best = (counts @ x for x in per)
        order = np.argsort(-s, kind="stable")
        ss, yy, cc = s[order], y[order], codes[order]
        end = np.append(ss[1:] != ss[:-1], True)
        au = []
        for c in counts:
            w = c[cc]
            tp, fp = np.cumsum(w * yy)[end], np.cumsum(w * (1 - yy))[end]
            au.append(np.trapezoid(np.append(0, tp) / tp[-1], np.append(0, fp) / fp[-1]))
        out[name] = {"utility": (obs - ina) / (best - ina), "auroc": np.array(au)}
    return out
