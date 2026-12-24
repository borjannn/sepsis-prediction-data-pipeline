"""Shared figure style: one look for the notebooks, the paper and the slides."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sepsis_mining.config import FIGURES

# Validated colour-blind-safe order; a colour always means the same thing within a figure family.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LIGHT_BLUE = "#9dc8f7"
SEPTIC, NON_SEPTIC = ORANGE, BLUE
HOSPITAL = {"A": BLUE, "B": ORANGE}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.markersize": 6,
    "legend.frameon": False, "legend.labelcolor": MUTED, "legend.fontsize": 8.5,
})  # fmt: skip


def grid(rows: int = 1, cols: int = 1, width: float = 7.2, height: float = 3.0, **kw):
    """Figure with panels; height is per row."""
    fig, axes = plt.subplots(rows, cols, figsize=(width, height * rows), layout="constrained", **kw)
    return fig, axes


def reference(ax: Axes, value: float, text: str | None = None, axis: str = "y") -> None:
    """Dashed reference line with its name."""
    (ax.axhline if axis == "y" else ax.axvline)(
        value, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1
    )
    if text and axis == "y":
        ax.annotate(text, (1, value), xycoords=("axes fraction", "data"), ha="right", va="bottom",
                    fontsize=8, color=MUTED, xytext=(0, 2), textcoords="offset points")  # fmt: skip
    elif text:
        ax.annotate(text, (value, 1), xycoords=("data", "axes fraction"), ha="left", va="top",
                    fontsize=8, color=MUTED, xytext=(3, 0), textcoords="offset points")  # fmt: skip


def dots(ax: Axes, y, x, low, high, color: str, label: str | None = None, marker="o") -> None:
    """Horizontal estimate-and-interval marks."""
    ax.hlines(y, low, high, color=color, lw=1.8, zorder=2)
    ax.plot(x, y, marker, color=color, mec="white", mew=1, ms=7, zorder=3, label=label)


def legend_below(fig: Figure, ax: Axes) -> None:
    """One legend under all panels, where it cannot cover data."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))


def save(fig: Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
