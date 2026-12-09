"""Two "Concern 2: Experiments only on limited combinations" slides (only the backbone one is shown) (sections/05_review.tex). Counted from the paper.

Rows: the experiments in the order they are presented (Latent Chaos first, outlined), from notes/paper_results_full.md:
  Latent Chaos (Fig. 1, 5-8)          Electricity, ETTh1           x iTransformer, TimeBase
  Main results (Tab. 1, 7)            all 6                        x all 6
  Loss-space ablation (Tab. 12)       ETTh1, ETTh2, ETTm1, ETTm2, Electricity  x DLinear
  Frozen AutoEncoder (Tab. 2, 8-10)   ETTh1, Electricity           x iTransformer, DLinear
  Loss weights (Fig. 3, 4)            ETTh1, ETTm1, Electricity    x iTransformer, CMoS, DLinear
  Input corruption (Tab. 14)          ETTh1                        x DLinear, PatchTST
  Pre-training budget (Tab. 13)       ETTh1, ETTh2, Electricity    x DLinear
  (Every experiment runs the same backbones on each of its datasets, so the counts below are exact.)
_datasets:  columns = datasets;  cell = number of backbones run on that dataset (white = not used)
_backbones: columns = backbones; cell = number of datasets that backbone was run on (white = not used)
Same style as the results heatmaps: viridis, colour bar on the right, no numbers in the cells.
Output: figures/generated/review_4_experiment_coverage_{datasets,backbones}.pdf
"""
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from _style import BACKBONES, DATASETS, FULL_H, FULL_W, INK, save

DS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "Traffic"]                  # column order on the slide
BB = ["PatchTST", "iTransformer", "TimeXer", "DLinear", "CMoS", "TimeBase"]          # as in the backbone table
EXPERIMENTS = [  # (label, datasets, backbones)
    ("Latent Chaos", ["Electricity", "ETTh1"], ["iTransformer", "TimeBase"]),
    ("Main results", DS, BB),
    ("Loss-space ablation", ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity"], ["DLinear"]),
    ("Frozen AutoEncoder", ["ETTh1", "Electricity"], ["iTransformer", "DLinear"]),
    ("Loss weights", ["ETTh1", "ETTm1", "Electricity"], ["iTransformer", "CMoS", "DLinear"]),
    ("Input corruption", ["ETTh1"], ["DLinear", "PatchTST"]),
    ("Pre-training budget", ["ETTh1", "ETTh2", "Electricity"], ["DLinear"]),
]
assert set(DS) == set(DATASETS) and set(BB) == set(BACKBONES)


def heat(columns, used, other, label):
    """Rows = experiments; cell = len(other) if the column is used, else empty (white)."""
    m = np.array([[len(e[other]) if c in e[used] else 0 for c in columns] for e in EXPERIMENTS], float)
    fig, ax = plt.subplots(figsize=(0.8 * FULL_W, FULL_H * 1.12))
    cmap = mpl.colormaps["viridis"].resampled(6).copy()
    cmap.set_bad("white")
    im = ax.imshow(np.ma.masked_where(m == 0, m), cmap=cmap, norm=mpl.colors.Normalize(0.5, 6.5), aspect="auto")
    for r in range(m.shape[0]):                                    # thin outline for the empty cells
        for c in range(m.shape[1]):
            if m[r, c] == 0:
                ax.add_patch(Rectangle((c - 0.46, r - 0.42), 0.92, 0.84, fill=False, ec="#C9D3E0", lw=0.6))
    ax.set_xticks(range(len(columns)), columns, rotation=30, ha="right")
    ax.set_yticks(range(len(EXPERIMENTS)), [""] + [e[0] for e in EXPERIMENTS[1:]])
    ax.text(-0.5, 0, EXPERIMENTS[0][0] + "  ", ha="right", va="center", color=INK,   # row label, drawn heavier
            path_effects=[pe.withStroke(linewidth=0.7, foreground=INK)])          # (no bold face in the font)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(EXPERIMENTS)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.add_patch(Rectangle((-0.5, -0.5), len(columns), 1, fill=False, ec=INK, lw=1.6, clip_on=False, zorder=5))  # Latent Chaos
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=range(1, 7))
    cb.set_label(label)
    cb.outline.set_visible(False)
    return fig


def main() -> None:
    save(heat(DS, 1, 2, "backbones used"), "_datasets")
    save(heat(BB, 2, 1, "datasets used"), "_backbones")


if __name__ == "__main__":
    main()
