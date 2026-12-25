"""LSTM against GRU against trees, on validation patients only.

    python -m sepsis_models.sequence

Two cells (GRU, LSTM) times two kinds of input, same training code and settings otherwise:
    engineered  the hand-built features that the trees get
    raw         each hour's measured values, what was measured, and hours since it last was
Every setup is fitted with several seeds. A metric is averaged over the seeds, and differences
are bootstrapped over patients, so both sources of noise are visible. The saved predictions also
cover test patients; this module drops them before computing anything.
"""

import json

import numpy as np
import polars as pl

from sepsis_models import metrics
from sepsis_models.evaluate import interval, read
from sepsis_models.paths import MINING, RESULTS

SEEDS = (0, 1, 2)
SETUPS = {
    "LightGBM": "lgbm_label_all_AB_s{}_reg2",
    "GRU, engineered features": "gru_label_engineered_AB_s{}_pooled",
    "LSTM, engineered features": "lstm_label_engineered_AB_s{}_pooled",
    "GRU, raw hours": "gru_label_raw_AB_s{}_pooled",
    "LSTM, raw hours": "lstm_label_raw_AB_s{}_pooled",
}
COMPARISONS = [
    ("LSTM, engineered features", "GRU, engineered features"),
    ("LSTM, raw hours", "GRU, raw hours"),
    ("LSTM, raw hours", "LSTM, engineered features"),
    ("LSTM, engineered features", "LightGBM"),
    ("LSTM, raw hours", "LightGBM"),
]
KEYS = ("utility", "auroc", "onset6h_auroc", "nonseptic_patients_alarmed")


def compare(hours: int | None) -> dict:
    everyone = pl.read_parquet(MINING / "labels.parquet").filter(pl.col("split") != "train")
    keep = (everyone["split"] == "validation").to_numpy()
    if hours:
        keep &= (everyone["row"] < hours).to_numpy()
    labels = everyone.filter(keep)
    models, boot = {}, {}
    for name, pattern in SETUPS.items():
        scores, thresholds, rows = {}, {}, []
        for seed in SEEDS:
            run_id = pattern.format(seed) + (f"_h{hours}" if hours else "")
            score, record = read(run_id, everyone)
            scores[str(seed)], thresholds[str(seed)] = score[keep], record["threshold"]
            e = metrics.evaluate(score[keep], labels, record["threshold"])
            rows.append({k: e[k] for k in KEYS} | {"fit_auroc": record["fit"]["auroc"]})
        b = metrics.bootstrap(scores, thresholds, labels)
        boot[name] = {k: np.mean([b[s][k] for s in b], axis=0) for k in ("utility", "auroc")}
        models[name] = {
            "seeds": rows,
            "mean": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
            "ci": {k: interval(v) for k, v in boot[name].items()},
        }
    differences = [
        {"a": a, "b": b}
        | {
            k: [models[a]["mean"][k] - models[b]["mean"][k], *interval(boot[a][k] - boot[b][k])]
            for k in ("utility", "auroc")
        }
        for a, b in COMPARISONS
    ]
    return {"models": models, "differences": differences}


def main() -> None:
    out = {"first_48_hours": compare(48), "all_hours": compare(None)}
    (RESULTS / "sequence.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for scope, r in out.items():
        print(f"\n{scope}: validation patients, mean of {len(SEEDS)} seeds")
        for name, m in r["models"].items():
            u = [s["utility"] for s in m["seeds"]]
            v, c = m["mean"], m["ci"]
            print(
                f"{name:27s} utility {v['utility']:.3f} [{c['utility'][0]:.3f}, "
                f"{c['utility'][1]:.3f}] seeds {min(u):.3f}-{max(u):.3f} | "
                f"AUROC {v['auroc']:.3f} [{c['auroc'][0]:.3f}, {c['auroc'][1]:.3f}] "
                f"fit {v['fit_auroc']:.3f} | onset6h {v['onset6h_auroc']:.3f} | "
                f"non-septic alarmed {v['nonseptic_patients_alarmed']:.0%}"
            )
        for d in r["differences"]:
            text = "  ".join(
                f"{k} {d[k][0]:+.3f} ({d[k][1]:+.3f} to {d[k][2]:+.3f})"
                for k in ("utility", "auroc")
            )
            print(f"{d['a']} minus {d['b']}: {text}")


if __name__ == "__main__":
    main()
