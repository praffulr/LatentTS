"""Slide "Add-on 1: ..." (sections/06_addon.tex): LatentTSF on three backbone types the paper did not test. Our runs.

Source: data/addon1_new_backbones_T720.txt (run log): SegRNN (RNN), TSMixer (MLP), TimeFilter (graph filter), each
        original and with LatentTSF, on the paper's 6 datasets; lookback 720, horizon T = 720 only, one seed.
Cell:   MSE reduction (%) = (Original - w/ LatentTSF) / Original, as on the paper's heatmap (results_1); > 0 = better.
        Same formatting as results_1: viridis, -5 to 50 %, colour bar on the right; only the bottom-right cell is
        printed as a reading anchor; cells with no reduction are white and show their value.
Note:   three TimeFilter + LatentTSF runs used a smaller batch than their originals (ETTm2, ETTh2: 64 vs. 256;
        Electricity: 2 vs. 8), so those three cells also differ in batch size.
Output: figures/generated/addon_0_new_backbones_mse.pdf
"""
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from _style import DATASETS, FULL_H, FULL_W, INK, ds_label, reduction, save

LOG = Path(__file__).resolve().parents[1] / "data" / "addon1_new_backbones_T720.txt"
NEW_BACKBONES = {"SegRNN": "RNN", "TSMixer": "MLP", "TimeFilter": "graph filter"}   # name: type
FILE_NAME = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1", "ETTm2": "ETTm2",
             "Electricity": "electricity", "Traffic": "traffic"}
RUN = re.compile(r"^\S*?_(Orig|Latent)_(\w+?)_(ETTh1|ETTh2|ETTm1|ETTm2|electricity|traffic)_pl720\S*\s*\n"
                 r"mae:([\d.]+), mse:([\d.]+)", re.M)


def load() -> dict:
    """{(backbone, file dataset name, 'Orig' | 'Latent'): MSE}"""
    return {(b, d, m): float(mse) for m, b, d, _, mse in RUN.findall(LOG.read_text())}


def main() -> None:
    mse = load()
    red = np.array([[reduction(mse[(b, FILE_NAME[d], "Orig")], mse[(b, FILE_NAME[d], "Latent")])
                     for b in NEW_BACKBONES] for d in DATASETS])
    print(f"   settings with MSE reduction > 0: {(red > 0).sum()} / {red.size}")

    fig, ax = plt.subplots(figsize=(0.7 * FULL_W, FULL_H))
    cmap = mpl.colormaps["viridis"].copy()
    cmap.set_bad("white")
    im = ax.imshow(np.ma.masked_where(red <= 0, red), cmap=cmap, norm=mpl.colors.Normalize(-5, 50), aspect="auto")
    ax.set_xticks(range(len(NEW_BACKBONES)), [f"{b}\n({t})" for b, t in NEW_BACKBONES.items()])
    ax.set_yticks(range(len(DATASETS)), [ds_label(d) for d in DATASETS])
    ax.set(ylabel="dataset (channels)")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.axhline(3.5, color="white", lw=3)
    i, j = red.shape[0] - 1, red.shape[1] - 1                      # reading anchor: bottom-right cell
    if red[i, j] > 0:
        ax.text(j, i, f"{red[i, j]:.0f} %", ha="center", va="center", fontsize=10, fontweight="bold", color=INK,
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    for r, c in zip(*np.nonzero(red <= 0)):                        # value of each white (no-reduction) cell
        ax.text(c, r, f"{red[r, c]:.0f} %".replace("-", "\u2212"), ha="center", va="center", fontsize=10,
                fontweight="bold", color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03, ticks=[0, 10, 20, 30, 40, 50])
    cb.set_label("MSE reduction (%)")
    cb.outline.set_visible(False)
    save(fig)


if __name__ == "__main__":
    main()
