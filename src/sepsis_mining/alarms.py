"""Alarm policies and alarm timing (D29, D30)."""

import numpy as np
import polars as pl

POLICIES = ("hourly", "latched")


def policy_score(score: np.ndarray, patient: np.ndarray, policy: str) -> np.ndarray:
    """Score to compare with the threshold. Rows sorted by patient, hour.

    A latched alarm stays on once it fires, which is the hourly rule applied to the running
    maximum of the score.
    """
    if policy == "hourly":
        return score
    if policy != "latched":
        raise ValueError(f"unknown policy {policy!r}")
    return (
        pl.DataFrame({"p": patient, "s": score})
        .select(pl.col("s").cum_max().over("p"))
        .to_series()
        .to_numpy()
    )


def threshold_at_burden(score: np.ndarray, patient: np.ndarray, septic: np.ndarray,
                        share: float) -> float:  # fmt: skip
    """Threshold at which `share` of non-septic patients is ever alarmed."""
    peak = (
        pl.DataFrame({"p": patient, "s": score, "septic": septic})
        .filter(~pl.col("septic"))
        .group_by("p")
        .agg(pl.col("s").max())["s"]
        .sort(descending=True)
    )
    return float(peak[max(int(round(share * len(peak))) - 1, 0)])


def alarm_timing(df: pl.DataFrame, alarm: np.ndarray) -> dict[str, float]:
    """Summary of first alarms. df needs patient_id, hour, T, prevalent."""
    d = df.select("patient_id", "hour", "T", "prevalent").with_columns(
        alarm=pl.Series(np.asarray(alarm).astype(bool))
    )
    patients = d.group_by("patient_id").agg(
        pl.col("T").first(),
        pl.col("prevalent").first(),
        first=pl.col("hour").filter(pl.col("alarm")).min(),
        alarm_hours=pl.col("alarm").sum(),
        hours=pl.len(),
    )
    septic = patients.filter(pl.col("T").is_not_null() & ~pl.col("prevalent"))
    healthy = patients.filter(pl.col("T").is_null())
    onset = pl.col("T") + 6
    first = pl.col("first")

    def share(frame: pl.DataFrame, condition: pl.Expr) -> float:
        return float(frame.select(condition.fill_null(False).mean()).item())

    lead = septic.filter(first.is_not_null()).select(onset - first).to_series()
    return {
        "septic_patients": septic.height,
        "septic_alarm_before_label": share(septic, first < pl.col("T")),
        "septic_alarm_before_onset": share(septic, first < onset),
        "septic_too_early": share(septic, first < onset - 12),
        "septic_in_reward_window": share(septic, first.is_between(onset - 12, onset + 3)),
        "septic_too_late": share(septic, first > onset + 3),
        "septic_never": share(septic, first.is_null()),
        "median_lead_hours_to_onset": float(lead.median()) if lead.len() else float("nan"),
        "nonseptic_patients": healthy.height,
        "nonseptic_ever_alarmed": share(healthy, first.is_not_null()),
        "false_alarm_hours_per_patient": float(healthy["alarm_hours"].mean()),
        "false_alarm_hours_per_patient_day": float(
            24 * healthy["alarm_hours"].sum() / healthy["hours"].sum()
        ),
        "prevalent_septic_patients": patients.filter(pl.col("prevalent")).height,
    }
