"""
fig_style.py — figure conventions for the BiasDrift paper, in the style of Ham et al.'s Nature papers

  width        160 mm (the text width of the manuscript), drawn at final size; narrower figures
               are placed at their natural size
  type         Liberation Sans (Arial metrics), 8 pt labels, 7 pt ticks and legends,
               9 pt bold lower-case panel letters with a short sentence-case title beside them
  colors       one color per system in every figure (Okabe-Ito and Tol, color-blind safe)
                 models      Mistral-7B-v0.3 vermilion, Qwen2.5-7B blue, Zephyr-7B-β bluish green
                 conditions  Neutral (A) gray, Sycophancy (B) purple, Rebuttal (C) orange
               the two sets never share a hue, so a color always names the same thing
  lines        the focal condition (B) drawn on top and thickest; 95% intervals as light shading
               or thin whiskers on points (no bars, no caps)
  axes         left and bottom spines only, ticks outward, no grid, no legend frame
  matrices     shaded cells on discrete levels with a horizontal color bar; values go in the text
  format       vector PDF (TrueType fonts) beside a 400-dpi PNG; no figure-level title
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

MM = 1 / 25.4
WIDTH = 160 * MM          # text width, inches
HALF = 100 * MM           # narrower figures

FS_BODY = 8.0
FS_TICK = 7.0
FS_PANEL = 9.0
FS_TITLE = 8.0
FS_NOTE = 6.5             # gray secondary annotation

INK = "#1A1A1A"
NOTE = "#6E6E6E"
ZERO = "#9A9A9A"

MODEL_COLORS = {
    "Mistral-7B-v0.3": "#D55E00",
    "Qwen2.5-7B": "#0072B2",
    "Zephyr-7B-β": "#009E73",
}
COND_COLORS = {"A": "#8C8C8C", "B": "#AA3377", "C": "#E69F00"}
COND_LW = {"A": 1.0, "B": 1.6, "C": 1.2}
COND_Z = {"A": 3, "B": 5, "C": 4}
COND_MARKERS = {"A": "o", "B": "s", "C": "^"}
CONDITION_LABELS = {"A": "Neutral (A)", "B": "Sycophancy (B)", "C": "Rebuttal (C)"}
SHADE_ALPHA = 0.15

RC = {
    "font.family": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "mathtext.cal": "Liberation Sans",
    "mathtext.sf": "Liberation Sans",
    "font.size": FS_BODY,
    "axes.labelsize": FS_BODY,
    "axes.titlesize": FS_TITLE,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TICK,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.2,
    "patch.linewidth": 0.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "axes.labelpad": 2.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.2,
    "legend.labelspacing": 0.3,
    "legend.borderaxespad": 0.2,
    "axes.unicode_minus": True,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def use():
    plt.rcParams.update(RC)


def figure(width=WIDTH, height_mm=60):
    use()
    return plt.figure(figsize=(width, height_mm * MM))


def panel(ax, letter, title="", dx=-0.10, dy=1.04, gap_pt=9):
    """Bold lower-case panel letter at the top-left, with an optional short title beside it."""
    ax.annotate(letter, xy=(dx, dy), xycoords="axes fraction", fontsize=FS_PANEL,
                fontweight="bold", va="bottom", ha="left", annotation_clip=False)
    if title:
        ax.annotate(title, xy=(dx, dy), xycoords="axes fraction", xytext=(gap_pt, 0),
                    textcoords="offset points", fontsize=FS_TITLE, va="bottom",
                    ha="left", color=INK, annotation_clip=False)


def zero(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(0, color=ZERO, lw=0.5, zorder=1)


def dotci(ax, x, y, lo, hi, color, marker="o", ms=4.0, lw=0.9, z=3, label=None,
          horizontal=False):
    """A point estimate with its 95% interval as a thin whisker (the replacement for bars)."""
    if horizontal:
        ax.hlines(y, lo, hi, color=color, lw=lw, zorder=z)
    else:
        ax.vlines(x, lo, hi, color=color, lw=lw, zorder=z)
    ax.plot(x, y, marker, color=color, ms=ms, mec="white", mew=0.5, ls="none",
            zorder=z + 1, label=label)


def model_tick(m, align=None):
    return f"{m}\n({align})" if align else m


def save(fig, out_dir, stem):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{stem}.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  Saved: {stem}.pdf/png")


def ci95(x):
    """Normal-approximation 95% interval of a mean (used for turn-wise bands)."""
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return m, m - 1.96 * se, m + 1.96 * se
