"""Utility, metrics, alarms, prediction files and run records (PLAN.md, B1a and E1)."""

import json

import numpy as np
import polars as pl
import pytest

pytest.importorskip("sklearn")
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from sepsis_mining import evaluate as ev  # noqa: E402
from sepsis_mining.alarms import alarm_timing, policy_score, threshold_at_burden  # noqa: E402
from sepsis_mining.predictions import prediction_frame, validate  # noqa: E402
from sepsis_mining.runs import start_run  # noqa: E402
from sepsis_mining.simulate import SimParams, simulate_cohort  # noqa: E402
from sepsis_mining.utility import (  # noqa: E402
    best_threshold,
    official,
    official_utility,
    utility,
)


@pytest.fixture(scope="module")
def cohort() -> pl.DataFrame:
    df = simulate_cohort(SimParams(n=400, intercept=-6), np.random.default_rng(0))
    return df.with_columns(split=pl.lit("validation"))


@pytest.fixture(scope="module")
def score(cohort) -> np.ndarray:
    noise = np.random.default_rng(1).normal(0, 0.5, cohort.height)
    return np.round(1 / (1 + np.exp(-(cohort["x_1"].to_numpy() + noise - 2))), 3)  # with ties


def by_patient(df: pl.DataFrame, values: np.ndarray) -> list[np.ndarray]:
    cuts = np.flatnonzero(np.diff(df["patient_id"].to_numpy())) + 1
    return np.split(np.asarray(values), cuts)


def test_fast_utility_equals_official_script(cohort, score):
    alarm = (score > 0.2).astype(int)
    labels = by_patient(cohort, cohort["sepsis_label"].to_numpy())
    fast = utility(alarm, cohort["u_pos"].to_numpy(), cohort["u_neg"].to_numpy())
    assert fast == pytest.approx(official_utility(labels, by_patient(cohort, alarm)), abs=1e-10)


def test_official_script_end_to_end(cohort, score, tmp_path):
    """Write the challenge's own file format and run the untouched script on it."""
    alarm = (score > 0.2).astype(int)
    for name in ("labels", "predictions"):
        (tmp_path / name).mkdir()
    y = cohort["sepsis_label"].to_numpy()
    parts = zip(
        by_patient(cohort, y), by_patient(cohort, score), by_patient(cohort, alarm), strict=True
    )
    for i, (labels, p, a) in enumerate(parts):
        rows = "\n".join(str(v) for v in labels)
        (tmp_path / "labels" / f"p{i:05d}.psv").write_text(f"SepsisLabel\n{rows}\n")
        rows = "\n".join(f"{u}|{v}" for u, v in zip(p, a, strict=True))
        text = f"PredictedProbability|PredictedLabel\n{rows}\n"
        (tmp_path / "predictions" / f"p{i:05d}.psv").write_text(text)
    auroc, auprc, *_, u = official().evaluate_sepsis_score(
        str(tmp_path / "labels"), str(tmp_path / "predictions")
    )
    assert u == pytest.approx(
        utility(alarm, cohort["u_pos"].to_numpy(), cohort["u_neg"].to_numpy())
    )
    assert auroc == pytest.approx(ev.auroc(y, score))
    assert auprc == pytest.approx(ev.average_precision(y, score))


def test_utility_reference_points(cohort):
    u_pos, u_neg = cohort["u_pos"].to_numpy(), cohort["u_neg"].to_numpy()
    assert utility(np.zeros(cohort.height), u_pos, u_neg) == 0
    assert utility(u_pos > u_neg, u_pos, u_neg) == pytest.approx(1)
    assert utility(cohort["sepsis_label"].to_numpy(), u_pos, u_neg) < 1


def test_best_threshold_is_the_best(cohort, score):
    u_pos, u_neg = cohort["u_pos"].to_numpy(), cohort["u_neg"].to_numpy()
    threshold, best = best_threshold(score, u_pos, u_neg)
    assert utility(score >= threshold, u_pos, u_neg) == pytest.approx(best)
    grid = [utility(score >= t, u_pos, u_neg) for t in np.unique(score)]
    assert best == pytest.approx(max(grid))


def test_metrics_match_sklearn(cohort, score):
    y = cohort["y_hazard"].to_numpy()
    assert ev.auroc(y, score) == pytest.approx(roc_auc_score(y, score))
    assert ev.average_precision(y, score) == pytest.approx(average_precision_score(y, score))


def test_same_hour_auroc_of_time_is_one_half(cohort, score):
    y, hour = cohort["y_window"].to_numpy(), cohort["hour"].to_numpy()
    assert ev.auroc(y, hour, block=hour) == 0.5
    # against a direct pair count
    good = pairs = 0.0
    for t in np.unique(hour):
        pos, neg = score[(hour == t) & (y == 1)], score[(hour == t) & (y == 0)]
        good += (pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()
        pairs += len(pos) * len(neg)
    assert ev.auroc(y, score, block=hour) == pytest.approx(good / pairs)


def test_bootstrap_equals_metric_on_resampled_rows(cohort, score):
    y, patient = cohort["sepsis_label"].to_numpy(), cohort["patient_id"].to_numpy()
    hour = cohort["hour"].to_numpy()
    u_pos, u_neg = cohort["u_pos"].to_numpy(), cohort["u_neg"].to_numpy()
    alarm = score > 0.2
    boot = ev.Bootstrap.create(patient, reps=3, seed=5)
    rows = np.repeat(np.arange(len(y)), boot.counts[1][boot.index(patient)])
    assert boot.auroc(y, score, patient)[1] == pytest.approx(roc_auc_score(y[rows], score[rows]))
    assert boot.average_precision(y, score, patient)[1] == pytest.approx(
        average_precision_score(y[rows], score[rows])
    )
    assert boot.auroc(y, score, patient, hour)[1] == pytest.approx(
        ev.auroc(y[rows], score[rows], hour[rows])
    )
    assert boot.utility(alarm, u_pos, u_neg, patient)[1] == pytest.approx(
        utility(alarm[rows], u_pos[rows], u_neg[rows])
    )


def test_calibration_of_true_risks_and_periods(cohort):
    rng = np.random.default_rng(2)
    p = rng.uniform(0.01, 0.3, 100_000)
    result = ev.calibration(rng.random(len(p)) < p, p)
    assert result["calibration_slope"] == pytest.approx(1, abs=0.05)
    assert result["calibration_intercept"] == pytest.approx(0, abs=0.05)
    u_pos, u_neg = cohort["u_pos"].to_numpy(), cohort["u_neg"].to_numpy()
    alarm, hour = np.ones(cohort.height), cohort["hour"].to_numpy()
    parts = ev.utility_by_period(alarm, u_pos, u_neg, hour)
    assert sum(parts.values()) == pytest.approx(utility(alarm, u_pos, u_neg))


def test_latched_alarm_stays_on_within_patient():
    patient = np.array([1, 1, 1, 2, 2])
    out = policy_score(np.array([0.1, 0.9, 0.2, 0.3, 0.1]), patient, "latched")
    assert out.tolist() == [0.1, 0.9, 0.9, 0.3, 0.3]


def test_alarm_timing_counts():
    def rows(pid, hours, T, prevalent=False):
        frame = pl.DataFrame({"patient_id": pid, "hour": list(hours)})
        return frame.with_columns(T=pl.lit(T, dtype=pl.Int32), prevalent=pl.lit(prevalent))

    df = pl.concat([
        rows("a", range(1, 30), 20), rows("b", range(1, 30), 20), rows("c", range(1, 11), None),
        rows("d", range(1, 11), None), rows("e", range(1, 10), 1, True),
    ])  # fmt: skip
    keys = list(zip(df["patient_id"], df["hour"], strict=True))
    alarm = np.array([k in {("a", 18), ("c", 3), ("c", 4)} for k in keys])
    t = alarm_timing(df, alarm)
    assert (t["septic_patients"], t["prevalent_septic_patients"]) == (2, 1)
    assert t["septic_in_reward_window"] == t["septic_never"] == 0.5
    assert t["median_lead_hours_to_onset"] == 8  # clinical onset at hour 26
    assert t["nonseptic_ever_alarmed"] == 0.5
    assert t["false_alarm_hours_per_patient"] == 1
    assert t["false_alarm_hours_per_patient_day"] == pytest.approx(24 * 2 / 20)


def test_threshold_at_burden(cohort, score):
    patient, septic = cohort["patient_id"].to_numpy(), cohort["T"].is_not_null().to_numpy()
    threshold = threshold_at_burden(score, patient, septic, 0.1)
    share = alarm_timing(cohort, score >= threshold)["nonseptic_ever_alarmed"]
    assert share == pytest.approx(0.1, abs=0.02)


def make_predictions(cohort, score):
    return prediction_frame(
        cohort, score, score > 0.2, risk_type="window_6h", threshold=0.2, policy="hourly",
        model_name="m", feature_set="values", fit_window="full", split="validation", run_id="r",
    )  # fmt: skip


def test_prediction_file_must_be_complete(cohort, score):
    good = make_predictions(cohort, score)
    validate(good, cohort)
    with pytest.raises(ValueError, match="expected every one"):
        validate(good.head(good.height - 1), cohort)
    with pytest.raises(ValueError, match="duplicate"):
        validate(pl.concat([good, good.head(1)]), cohort)
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate(good.with_columns(predicted_risk=pl.lit(float("nan"))), cohort)


def test_run_record_is_complete_even_on_failure(tmp_path):
    with pytest.raises(RuntimeError), start_run("t", {"a": 1}, results_dir=tmp_path, seed=7) as run:
        run.metrics["x"] = np.float64(0.5)
        raise RuntimeError
    record = json.loads((run.out_dir / "run.json").read_text())
    assert record["status"] == "failed" and record["seed"] == 7 and record["metrics"] == {"x": 0.5}
    assert {"git_commit", "git_dirty", "config_hash", "data_version", "packages", "seconds"} <= set(
        record
    )
