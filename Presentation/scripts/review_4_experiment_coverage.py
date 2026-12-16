"""Two "Concern 2: Experiments only on limited combinations" slides (only the backbone one is shown) (sections/05_review.tex). Counted from the paper.

Rows: the experiments in the order the results section shows them (main results first), then Latent Chaos last,
outlined; from notes/paper_results_full.md:
  Main results (Tab. 1, 7)            all 6                        x all 6
  Loss-space ablation (Tab. 12)       ETTh1, ETTh2, ETTm1, ETTm2, Electricity  x DLinear
  Perceptual loss (Fig. 3)            ETTh1, ETTm1, Electricity    x iTransformer, CMoS, DLinear
  Structured dynamics (Tab. 3 = 11)   ETTh1, Electricity           x no backbone: measured on the AutoEncoder's states,
                                                                     so in the backbone view the whole row is ONE bar
                                                                     coloured "2 datasets" (not split into cells); in the
                                                                     dataset view the two datasets are hatched
  Frozen AutoEncoder (Tab. 2, 8-10)   ETTh1, Electricity           x iTransformer, DLinear
  Input corruption (Tab. 14)          ETTh1                        x DLinear, PatchTST
  Latent Chaos (Fig. 1, 5-8)          Electricity, ETTh1           x iTransformer, TimeBase
  Not in the results section: pre-training budget (Tab. 13; ETTh1, ETTh2, Electricity x DLinear),
  loss-weight heatmaps (Fig. 4; same settings as Fig. 3), latent dimension (Tab. 15; Traffic x PatchTST).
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
EXPERIMENTS = [  # (label, datasets, backbones); order as in the results section, Latent Chaos last (outlined)
    ("Main results", DS, BB),
    ("Loss-space ablation", ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity"], ["DLinear"]),
    ("Perceptual loss", ["ETTh1", "ETTm1", "Electricity"], ["iTransformer", "CMoS", "DLinear"]),
    ("Structured dynamics", ["ETTh1", "Electricity"], None),        # AutoEncoder states: no backbone
    ("Frozen AutoEncoder", ["ETTh1", "Electricity"], ["iTransformer", "DLinear"]),
    ("Input corruption", ["ETTh1"], ["DLinear", "PatchTST"]),
    ("Latent Chaos", ["Electricity", "ETTh1"], ["iTransformer", "TimeBase"]),
]
HIGHLIGHT = len(EXPERIMENTS) - 1                                     # Latent Chaos: outlined, label drawn heavier
assert set(DS) == set(DATASETS) and set(BB) == set(BACKBONES)


def heat(columns, used, other, label):
    """Rows = experiments; cell = len(other) if the column is used, else empty (white).
    Rows with backbones None (no backbone) are drawn separately, see below."""
    m = np.array([[0 if e[2] is None else (len(e[other]) if c in e[used] else 0) for c in columns]
                  for e in EXPERIMENTS], float)
    free = [r for r, e in enumerate(EXPERIMENTS) if e[2] is None]   # backbone-independent rows
    fig, ax = plt.subplots(figsize=(0.8 * FULL_W, FULL_H * 1.12))
    cmap = mpl.colormaps["viridis"].resampled(6).copy()
    cmap.set_bad("white")
    im = ax.imshow(np.ma.masked_where(m == 0, m), cmap=cmap, norm=mpl.colors.Normalize(0.5, 6.5), aspect="auto")
    for r in range(m.shape[0]):                                    # thin outline for the empty cells
        for c in range(m.shape[1]):
            if m[r, c] == 0 and r not in free:
                ax.add_patch(Rectangle((c - 0.46, r - 0.42), 0.92, 0.84, fill=False, ec="#C9D3E0", lw=0.6))
    ax.set_xticks(range(len(columns)), columns, rotation=30, ha="right")
    ax.set_yticks(range(len(EXPERIMENTS)), ["" if r == HIGHLIGHT else e[0] for r, e in enumerate(EXPERIMENTS)])
    ax.text(-0.5, HIGHLIGHT, EXPERIMENTS[HIGHLIGHT][0] + "  ", ha="right", va="center", color=INK,  # drawn heavier
            path_effects=[pe.withStroke(linewidth=0.7, foreground=INK)])          # (no bold face in the font)
    for r in free:                                                 # rows without a backbone
        e = EXPERIMENTS[r]
        if used == 2:      # backbone view: ONE bar over all backbones, coloured by its number of datasets
            ax.add_patch(Rectangle((-0.5, r - 0.5), len(columns), 1, fc=cmap(im.norm(len(e[1]))), ec="white",
                                   lw=2, zorder=3))
        else:              # dataset view: its datasets hatched (no backbone count to colour by)
            for c, d in enumerate(columns):
                if d in e[1]:
                    ax.add_patch(Rectangle((c - 0.46, r - 0.42), 0.92, 0.84, fill=False, ec=INK, lw=0.6,
                                           hatch="////", zorder=3))
                else:
                    ax.add_patch(Rectangle((c - 0.46, r - 0.42), 0.92, 0.84, fill=False, ec="#C9D3E0", lw=0.6))
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(EXPERIMENTS)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.add_patch(Rectangle((-0.5, HIGHLIGHT - 0.5), len(columns), 1, fill=False, ec=INK, lw=1.6,  # Latent Chaos
                           clip_on=False, zorder=5))
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=range(1, 7))
    cb.set_label(label)
    cb.outline.set_visible(False)
    return fig


def main() -> None:
    save(heat(DS, 1, 2, "backbones used"), "_datasets")
    save(heat(BB, 2, 1, "datasets used"), "_backbones")


if __name__ == "__main__":
    main()
