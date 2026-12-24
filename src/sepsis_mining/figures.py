"""Figures for docs/MODELLING.md, drawn from results/final.json only.

python -m sepsis_mining.figures
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sepsis_mining.paths import RESULTS, ROOT

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
OUT = ROOT / "docs" / "figures"


def axes(width, height, columns=1):
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "sans-serif",
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
        }
    )
    fig, ax = plt.subplots(1, columns, figsize=(width, height), facecolor=SURFACE, squeeze=False)
    for a in ax[0]:
        a.set_facecolor(SURFACE)
        a.grid(axis="x", color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
    return fig, ax[0]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    r = json.loads((RESULTS / "final.json").read_text(encoding="utf-8"))
    rows = sorted(r["models"].items(), key=lambda kv: kv[1]["test"]["utility"])
    fig, (ax,) = axes(8, 4.6)
    for i, (_, m) in enumerate(rows):
        lo, hi = m["ci"]["utility"]
        ax.plot([lo, hi], [i, i], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(m["test"]["utility"], i, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE)
        ax.text(0.53, i, f"{m['test']['utility']:.3f}", va="center", ha="right", color=INK)
    ax.set_yticks(range(len(rows)), [k for k, _ in rows])
    ax.set_xlim(0, 0.53)
    ax.set_xlabel("Normalised challenge utility on test patients (dot) with 95% interval")
    ax.set_title("Challenge utility by model", loc="left", fontweight="bold")
    save(fig, "test_utility.png")

    names = [
        "ICU time only",
        "Hazard, all",
        "Hazard, physiology",
        "LightGBM, measurement habits",
        "LightGBM, physiology",
        "LightGBM, all",
    ]
    fig, both = axes(9.5, 3.8, 2)
    for ax, (site, other) in zip(both, (("A", "B"), ("B", "A")), strict=True):
        for i, n in enumerate(names):
            home = r["cross_hospital"][f"{n} | {site}->{site}"]["auroc"]
            away = r["cross_hospital"][f"{n} | {other}->{site}"]["auroc"]
            ax.plot([home, away], [i, i], color=GRID, linewidth=3, zorder=1)
            ax.plot(
                home,
                i,
                "o",
                color=BLUE,
                markersize=9,
                markeredgecolor=SURFACE,
                label="trained at the same hospital" if i == 0 else None,
            )
            ax.plot(
                away,
                i,
                "D",
                color=ORANGE,
                markersize=8,
                markeredgecolor=SURFACE,
                label="trained at the other hospital" if i == 0 else None,
            )
        ax.set_yticks(range(len(names)), names if site == "A" else [""] * len(names))
        ax.set_xlim(0.63, 0.89)
        ax.set_xlabel("AUROC, challenge label")
        ax.set_title(f"Tested at hospital {site}", loc="left", fontweight="bold")
    fig.legend(
        *both[0].get_legend_handles_labels(),
        loc="lower center",
        ncols=2,
        frameon=False,
        bbox_to_anchor=(0.55, -0.09),
    )
    save(fig, "cross_hospital.png")

    fig, both = axes(8.5, 3.9, 2)
    picks = (
        ("Hazard, logit link", "Onset this hour"),
        ("LightGBM, 6 h window", "Onset within 6 h"),
    )
    for ax, (n, what) in zip(both, picks, strict=True):
        pts = [(100 * a, 100 * b) for a, b in r["calibration"][n]["bins"]]
        top = 1.08 * max(max(p) for p in pts)
        ax.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.plot(*zip(*pts, strict=True), "o-", color=BLUE, linewidth=2, markersize=6)
        ax.set_xlabel("Predicted risk, %")
        ax.set_ylabel("Observed, %")
        ax.set_title(f"{n}\n{what}", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, "calibration.png")


if __name__ == "__main__":
    main()
