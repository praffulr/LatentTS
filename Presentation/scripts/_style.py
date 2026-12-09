"""Shared plot style and helpers for every figure script in this folder.

Naming rule: scripts/<name>.py writes figures/generated/<name>.pdf, or <name>_<part>.pdf if it makes several
(save() takes the name from the script).

Colours are fixed samples of matplotlib's viridis map (colour-blind safe); meaning is fixed across slides:
    LATENT (blue)  = latent space / LatentTSF        OBS (green) = observation space / plain backbone
    THIRD (teal), FOURTH (purple), INK (near-black) = any other series
Heatmaps use reversed viridis (yellow = lowest error = best), as the paper's Fig. 4.
No grey anywhere and no gridlines: both disappear on a projector.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "figures" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

LATENT = "#355F8D"        # viridis(0.30): LatentTSF / latent space
LATENT_LIGHT = "#9DB2CB"  # LATENT mixed 50 % with white: partial latent-space variant (e.g. without L_Align)
OBS = "#7AD151"           # viridis(0.80): observation space / plain backbone
OBS_LIGHT = "#BCE8A8"     # OBS mixed 50 % with white: background curve behind highlighted observation stretches
THIRD = "#1E9C89"         # viridis(0.55)
FOURTH = "#440154"        # viridis(0.00)
INK = "#1A1A1A"
CMAP_BEST_YELLOW = mpl.colormaps["viridis"].reversed()

CM = 1 / 2.54
FULL_W, FULL_H = 14.3 * CM, 5.4 * CM   # results slides: one plot over the whole slide width
SIDE_W, SIDE_H = 9.6 * CM, 5.8 * CM    # plot next to a text column

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

DATASETS = ["ETTm1", "ETTm2", "ETTh1", "ETTh2", "Electricity", "Traffic"]   # ascending channel count
CHANNELS = {"ETTm1": 7, "ETTm2": 7, "ETTh1": 7, "ETTh2": 7, "Electricity": 321, "Traffic": 862}
BACKBONES = ["CMoS", "DLinear", "PatchTST", "TimeBase", "TimeXer", "iTransformer"]
HORIZONS = [96, 192, 336, 720]


def ds_label(d: str) -> str:
    """Dataset name with its channel count, e.g. 'Electricity (321)'."""
    return f"{d} ({CHANNELS[d]})"


def reduction(old: float, new: float) -> float:
    """Error reduction in % (positive = new is better)."""
    return 100.0 * (old - new) / old


def legend_above(fig, handles, labels, **kw) -> None:
    """One legend row centred above the plot area (same place on every results slide)."""
    kw = {"handlelength": 1.4, "columnspacing": 1.6, **kw}
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels), **kw)


def save(fig, suffix: str = "") -> None:
    """Write figures/generated/<calling script's name><suffix>.pdf."""
    path = OUT / f"{Path(sys.argv[0]).stem}{suffix}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path.relative_to(OUT.parents[1]))
