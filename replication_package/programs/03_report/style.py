"""Shared figure style for the replication report.

Restrained, research-desk look: white surface, one accent per role, light solid grid,
no top/right spines, a left-aligned title with a grey subtitle, and a source line at the foot.

Color roles (validated with the dataviz palette checker, all pairs, light mode):
  PAPER   - ink, hollow markers (the published numbers)
  REP     - blue  #257de0 (our replication)
  EXT     - orange #f47230 (extension / out-of-sample period)
Orange and aqua sit below 3:1 contrast on white, so they always carry a direct label.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
REP = "#257de0"
EXT = "#f47230"
AQUA = "#00b894"
PAPER = INK

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "results" / "replication" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CM = 1 / 2.54
FULL_W = 17 * CM


def apply():
    mpl.rcParams.update({
        "font.family": "Segoe UI",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 6,
        "axes.labelsize": 8.5,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 4,
        "ytick.major.pad": 4,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.handlelength": 1.6,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,
    })


def header(fig, title, subtitle=None, y=1.0):
    fig.text(0.0, y + 0.06, title, ha="left", va="bottom", fontsize=11.5,
             fontweight="semibold", color=INK, transform=fig.transFigure)
    if subtitle:
        fig.text(0.0, y + 0.015, subtitle, ha="left", va="bottom", fontsize=8.5,
                 color=INK_2, transform=fig.transFigure)


def footer(fig, text, y=-0.04):
    fig.text(0.0, y, text, ha="left", va="top", fontsize=7, color=INK_2,
             transform=fig.transFigure, wrap=True)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    print("saved", FIG_DIR / f"{name}.png")
