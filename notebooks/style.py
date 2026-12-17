"""Figure style and helpers for the notebook.

Conventions: solid lw=1.5 data, dashed lw=0.8 references, grid alpha=0.3
lw=0.5, frameless legends, axis labels at 13 pt and panel titles at 9 pt.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dtherm import io

ROOT = Path(__file__).resolve().parent.parent
DATA, FIGS = ROOT / "data", ROOT / "figures"
DPI = 350
plt.rcParams["figure.dpi"] = 140

PANEL = (3.5, 3.0)  # one panel
WIDE = (7.2, 3.0)   # full width
GRID = (7.2, 4.4)   # 2 x 3 tiles


def load(name):
    return io.load(DATA / name)


def new_fig(figsize=PANEL, **kw):
    return plt.subplots(figsize=figsize, layout="constrained", **kw)


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / name, dpi=DPI)


def kcolors(n):
    """Viridis from the blue end; the dark foot is used only for more than five curves."""
    lo = 0.30 if n <= 5 else 0.05
    return plt.cm.viridis(np.linspace(lo, 0.90, n))


def finish(ax, xlabel, ylabel, legend_loc=None, log=False):
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.grid(True, which="both" if log else "major", alpha=0.3, lw=0.5)
    if legend_loc:
        ax.legend(fontsize=9, frameon=False, loc=legend_loc)
