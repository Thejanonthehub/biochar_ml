"""Shared figure style (static PNGs for reports/papers)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 2, "figure.dpi": 150,
})


def parity(ax, y_true, y_pred, title, color=SERIES[0], label=None):
    lo = 0
    hi = float(np.nanmax([np.nanmax(y_true), np.nanmax(y_pred)])) * 1.05
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--", zorder=1)
    ax.scatter(y_true, y_pred, s=18, color=color, alpha=0.7, edgecolor=SURFACE, linewidth=0.6,
               zorder=2, label=label)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Measured qe (mg/g)"); ax.set_ylabel("Predicted qe (mg/g)")
    ax.set_title(title, loc="left")
    ax.set_aspect("equal")
