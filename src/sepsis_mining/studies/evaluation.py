"""Compare all models on validation patients (E2) and, once, on test patients (E3)."""

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
import yaml

from sepsis_mining.alarms import POLICIES, alarm_timing, policy_score, threshold_at_burden
from sepsis_mining.config import CONFIGS, load_config
from sepsis_mining.data import load_table
from sepsis_mining.evaluate import (
    Bootstrap,
    auroc,
    average_precision,
    calibration,
    interval,
    utility_by_period,
)
from sepsis_mining.predictions import prediction_frame, write_predictions
from sepsis_mining.runs import Run, start_run
from sepsis_mining.studies.common import save_table
from sepsis_mining.studies.zoo import BY_NAME, SPECS, Spec, load_model, risk
from sepsis_mining.utility import best_threshold, utility

FIRST48_LAST = 42  # last hour whose 6-hour window ends by hour 48 (D6)
BURDENS = (0.10, 0.20)


@dataclass
class Split:
    """Arrays of one split, so that every model is scored on exactly the same rows."""

    table: pl.DataFrame
    boot: Bootstrap

    @classmethod
    def load(cls, table: pl.DataFrame, name: str, reps: int, seed: int) -> "Split":
        rows = table.filter(pl.col("split") == name)
        return cls(rows, Bootstrap.create(rows["patient_id"].to_numpy(), reps, seed))

    def __getitem__(self, column: str) -> np.ndarray:
        return self.table[column].to_numpy()


def choose(score: np.ndarray, s: Split) -> dict[str, Any]:
    """Policy and threshold with the highest validation utility (D29)."""
    options = {}
    for policy in POLICIES:
        p = policy_score(score, s["patient_id"], policy)
        options[policy] = best_threshold(p, s["u_pos"], s["u_neg"])
    policy = max(options, key=lambda k: options[k][1])
    return {
        "policy": policy,
        "threshold": options[policy][0],
        **{f"validation_utility_{k}": v[1] for k, v in options.items()},
    }


def window_metrics(score: np.ndarray, s: Split, mask: np.ndarray) -> tuple[dict, dict]:
    """Metrics of the 6-hour target on the rows in `mask`, and their bootstrap samples."""
    y, p, hour = s["y_window"][mask], score[mask], s["hour"][mask]
    patient, hospital = s["patient_id"][mask], s["hospital"][mask]
    point = {
        "auroc": auroc(y, p),
        "auprc": average_precision(y, p),
        "auroc_same_hour": auroc(y, p, hour),
    }
    boot = {
        "auroc": s.boot.auroc(y, p, patient),
        "auprc": s.boot.average_precision(y, p, patient),
        "auroc_same_hour": s.boot.auroc(y, p, patient, hour),
    }
    for h in "AB":
        m = hospital == h
        point[f"auroc_{h}"] = auroc(y[m], p[m])
        point[f"auroc_same_hour_{h}"] = auroc(y[m], p[m], hour[m])
    return point, boot


def evaluate_model(
    spec: Spec, score: np.ndarray, s: Split, choice: dict, burdens: dict[float, float]
) -> tuple[dict, dict, np.ndarray, list[dict]]:
    """One row of the comparison table, bootstrap samples, alarms, and equal-burden rows."""
    hour, patient = s["hour"], s["patient_id"]
    mask = s["in_window"]
    if spec.fit_window == "first48":
        mask = mask & (hour <= FIRST48_LAST)
    row, boot = window_metrics(score, s, mask)
    row = {"model": spec.name, "label": spec.label, "fit_window": spec.fit_window, **row}
    if spec.kind != "rule":
        row |= calibration(s["y_window"][mask], score[mask])
    p = policy_score(score, patient, choice["policy"])
    alarm = (p >= choice["threshold"]).astype(float)
    if spec.fit_window == "full":
        u_pos, u_neg = s["u_pos"], s["u_neg"]
        boot["utility"] = s.boot.utility(alarm, u_pos, u_neg, patient)
        row |= {
            "official_auroc": auroc(s["sepsis_label"], score),
            "official_auprc": average_precision(s["sepsis_label"], score),
            "policy": choice["policy"], "threshold": choice["threshold"],
            "utility": utility(alarm, u_pos, u_neg),
            **utility_by_period(alarm, u_pos, u_neg, hour),
            **alarm_timing(s.table, alarm),
        }  # fmt: skip
    at_burden = []
    if spec.fit_window == "full":
        for share, threshold in burdens.items():
            timing = alarm_timing(s.table, policy_score(score, patient, "latched") >= threshold)
            at_burden.append({"model": spec.name, "label": spec.label, "target_burden": share,
                              "threshold": threshold, **timing})  # fmt: skip
    return row, boot, alarm, at_burden


def with_intervals(rows: list[dict], boots: dict[str, dict]) -> pl.DataFrame:
    for row in rows:
        for metric, values in boots[row["model"]].items():
            row[f"{metric}_low"], row[f"{metric}_high"] = interval(values)
    return pl.DataFrame(rows, infer_schema_length=None)


def differences(rows: list[dict], boots: dict[str, dict], pairs) -> pl.DataFrame:
    """Paired differences between models, on the same patient resamples (D31)."""
    by_name, out = {r["model"]: r for r in rows}, []
    for a, b in pairs:
        if a not in by_name or b not in by_name:
            continue
        for metric in boots[a].keys() & boots[b].keys():
            low, high = interval(boots[a][metric] - boots[b][metric])
            out.append({"model": a, "minus": b, "metric": metric,
                        "difference": by_name[a][metric] - by_name[b][metric],
                        "low": low, "high": high})  # fmt: skip
    return pl.DataFrame(out).sort("model", "minus", "metric")


PAIRS = (
    ("logit_values", "logit_time"), ("logit_vm", "logit_time"), ("logit_vm", "logit_values"),
    ("hazard_vm", "logit_vm"), ("hazard_vm", "hazard_time"), ("cloglog_vm", "hazard_vm"),
    ("lgbm_values", "logit_values"), ("lgbm_vm", "logit_vm"), ("lgbm_all", "lgbm_vm"),
    ("lgbm_all", "logit_vm"), ("logit_vm", "hour_rule"), ("lgbm_all", "hour_rule"),
    ("logit_vm", "sirs"), ("logit_vm_48", "logit_values_48"), ("hazard_vm_48", "logit_vm_48"),
)  # fmt: skip


def score_all(rows: pl.DataFrame, names: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for name in names:
        spec = BY_NAME[name]
        out[name] = risk(spec, None if spec.kind == "rule" else load_model(name), rows)
    return out


def compare(r: Run, s: Split, split: str, scores: dict, final: dict) -> pl.DataFrame:
    """Evaluate every model with fixed choices; write prediction files and tables."""
    rows, boots, burden_rows = [], {}, []
    for name, score in scores.items():
        spec, choice = BY_NAME[name], final[name]
        burdens = {float(k): v for k, v in choice["burden_thresholds"].items()}
        row, boots[name], alarm, at_burden = evaluate_model(spec, score, s, choice, burdens)
        rows.append(row)
        burden_rows += at_burden
        frame = prediction_frame(
            s.table, score, alarm, risk_type=spec.risk_type, threshold=choice["threshold"],
            policy=choice["policy"], model_name=name, feature_set=spec.features,
            fit_window=spec.fit_window, split=split, run_id=r.run_id,
        )  # fmt: skip
        write_predictions(frame, s.table, r.artifact(r.out_dir / f"predictions_{name}.parquet"))
        print(name, {k: round(row[k], 3) for k in ("auroc", "auroc_same_hour", "auprc")},
              round(row.get("utility", float("nan")), 3), flush=True)  # fmt: skip
    table = with_intervals(rows, boots)
    save_table(r, table, f"{split}_models")
    save_table(r, differences(rows, boots, PAIRS), f"{split}_differences")
    save_table(r, pl.DataFrame(burden_rows), f"{split}_equal_burden")
    r.metrics |= {row["model"]: {k: row.get(k) for k in ("auroc", "auroc_same_hour", "utility")}
                  for row in rows}  # fmt: skip
    return table


def validate(names: list[str] | None = None, reps: int = 1000, seed: int = 2026) -> pl.DataFrame:
    """E2: choose thresholds and policies on validation patients and write configs/final.yaml."""
    df, version = load_table()
    names = names or [s.name for s in SPECS]
    s = Split.load(df, "validation", reps, seed)
    scores = score_all(s.table, names)
    septic = s.table["T"].is_not_null().to_numpy()
    final: dict[str, Any] = {}
    for name, score in scores.items():
        latched = policy_score(score, s["patient_id"], "latched")
        final[name] = choose(score, s) | {
            "burden_thresholds": {
                str(b): threshold_at_burden(latched, s["patient_id"], septic, b) for b in BURDENS
            }
        }
    config = {"final": False, "bootstrap": reps, "seed": seed, "data_version": version,
              "models": final}  # fmt: skip
    with start_run("validation", config, data_version=version, seed=seed) as r:
        table = compare(r, s, "validation", scores, final)
    header = (
        "# Choices made on validation patients (E2). Written by `sepsis_mining validate`.\n"
        "# `final: true` allows the test split to be scored; set it by hand, once (PLAN.md §9).\n"
    )
    text = yaml.safe_dump(json.loads(json.dumps(config)), sort_keys=False)
    (CONFIGS / "final.yaml").write_text(header + text, encoding="utf-8")
    return table


def final_test(config: str = "final") -> pl.DataFrame:
    """E3: score the test split with the committed choices. Refuses unless `final: true`."""
    cfg = load_config(config)
    if cfg.get("final") is not True:
        raise PermissionError("test split is locked: configs/final.yaml does not say `final: true`")
    df, version = load_table()
    if version != cfg["data_version"]:
        raise ValueError(f"data version is {version}, choices were made on {cfg['data_version']}")
    s = Split.load(df, "test", cfg["bootstrap"], cfg["seed"])
    with start_run("test", cfg, data_version=version, seed=cfg["seed"]) as r:
        return compare(r, s, "test", score_all(s.table, list(cfg["models"])), cfg["models"])
